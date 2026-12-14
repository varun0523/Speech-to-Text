import json
import asyncio
import numpy as np
import av
import time
import threading
from channels.generic.websocket import (AsyncJsonWebsocketConsumer,AsyncWebsocketConsumer)
from ..views import model

MODEL_INFERENCE_LOCK = threading.Lock()

class SpeakerTestConsumer(AsyncJsonWebsocketConsumer):

    async def connect(self):
        await self.accept()

        await self.send_json({
            "type": "connection",
            "message": "WebSocket connected successfully!"
        })

    async def receive_json(self, content):
        message = content.get("message", "")

        await self.send_json({
            "type": "response",
            "message": f"Server received: {message}"
        })

    async def disconnect(self, close_code):
        print(f"WebSocket disconnected: {close_code}")




class LiveAudioConsumer(AsyncWebsocketConsumer):

    INPUT_SAMPLE_RATE = 48000
    OUTPUT_SAMPLE_RATE = 16000

    WINDOW_SECONDS = 3
    MIN_FINAL_SECONDS = 0.5

    SUPPORTED_LANGUAGES = [
        "te", "hi", "en", "ta", "kn", "ml",
        "mr", "gu", "pa", "or", "as", "bn"
    ]

    # ==========================================
    # RESET AUDIO STATE
    # ==========================================

    def reset_audio_state(self):

        self.audio_chunks = 0
        self.total_bytes = 0
        self.total_samples = 0

        self.audio_buffer = np.array([], dtype=np.float32)

        self.window_samples = (
            self.sample_rate * self.WINDOW_SECONDS
        )

        # Position of the first sample in audio_buffer
        self.buffer_start_sample = 0

    # ==========================================
    # CONNECT
    # ==========================================

    async def connect(self):

        self.connected = True
        self.audio_started = False

        self.language = "te"
        self.sample_rate = self.INPUT_SAMPLE_RATE

        self.reset_audio_state()

        # Unlimited queue: never discard pending audio.
        self.audio_queue = asyncio.Queue()

        self.worker_task = asyncio.create_task(
            self.transcription_worker()
        )

        await self.accept()

        await self.send(text_data=json.dumps({
            "type": "connection",
            "message": "Live audio connected successfully"
        }))

    # ==========================================
    # AUDIO RESAMPLING
    # ==========================================

    def resample_audio(self, audio_samples, input_rate):

        if len(audio_samples) == 0:
            return np.array([], dtype=np.float32)

        frame = av.AudioFrame.from_ndarray(
            audio_samples.reshape(1, -1),
            format="flt",
            layout="mono"
        )

        frame.sample_rate = input_rate

        resampler = av.AudioResampler(
            format="fltp",
            layout="mono",
            rate=self.OUTPUT_SAMPLE_RATE
        )

        output = []

        converted_frames = resampler.resample(frame)
        flushed_frames = resampler.resample(None)

        for converted_frame in converted_frames + flushed_frames:

            samples = converted_frame.to_ndarray()

            output.append(
                samples.reshape(-1).astype(np.float32)
            )

        if not output:
            return np.array([], dtype=np.float32)

        return np.concatenate(output)

    # ==========================================
    # MODEL INFERENCE
    # ==========================================

    def run_model_inference(self, audio_16k, language):

        with MODEL_INFERENCE_LOCK:

            return model.transcribe_samples(
                audio_16k,
                language=language
            )

    async def transcribe_window(self, audio_16k, language):

        start_time = time.perf_counter()

        transcription = await asyncio.to_thread(
            self.run_model_inference,
            audio_16k,
            language
        )

        inference_time = time.perf_counter() - start_time

        print(
            f"TRANSCRIPTION TIME: {inference_time:.2f} seconds"
        )

        return transcription, inference_time

    # ==========================================
    # ADD AUDIO TO QUEUE
    # ==========================================

    async def enqueue_audio_window(
        self,
        audio_samples,
        sample_position
    ):

        if len(audio_samples) == 0:
            return

        audio_16k = self.resample_audio(
            audio_samples,
            self.sample_rate
        )

        await self.audio_queue.put((
            audio_16k.copy(),
            self.language,
            sample_position
        ))

        print(
            "Audio queued:",
            "Position:", sample_position,
            "Duration:",
            round(len(audio_16k) / self.OUTPUT_SAMPLE_RATE, 2),
            "Queue size:", self.audio_queue.qsize()
        )

    # ==========================================
    # TRANSCRIPTION WORKER
    # ==========================================

    async def transcription_worker(self):

        print("Transcription worker started")

        try:

            while self.connected:

                audio_16k, language, sample_position = (
                    await self.audio_queue.get()
                )
                print("WORKER RECEIVED WINDOW:", sample_position)

                try:

                    transcription, inference_time = (
                        await self.transcribe_window(
                            audio_16k,
                            language
                        )
                    )

                    # Only ignore results after disconnection.
                    # Do not ignore results merely because
                    # the user pressed Stop Recording.

                    if not self.connected:
                        continue

                    if transcription and str(transcription).strip():

                        await self.send(text_data=json.dumps({
                            "type": "transcription",
                            "language": language,
                            "text": str(transcription).strip(),
                            "inference_time": round(
                                inference_time, 2
                            ),
                            "audio_sample_position": sample_position,
                            "input_sample_rate": self.sample_rate,
                            "output_sample_rate": self.OUTPUT_SAMPLE_RATE,
                            "duration_seconds": round(
                                len(audio_16k) / self.OUTPUT_SAMPLE_RATE,
                                2
                            ),
                            "message": "Transcription generated successfully"
                        }))

                except asyncio.CancelledError:
                    raise

                except Exception as error:

                    print("TRANSCRIPTION WORKER ERROR:", error)

                    if self.connected:

                        try:

                            await self.send(text_data=json.dumps({
                                "type": "error",
                                "message": f"Transcription failed: {str(error)}"
                            }))

                        except Exception:
                            print("Unable to send worker error")

                finally:

                    self.audio_queue.task_done()

        except asyncio.CancelledError:

            print("Transcription worker cancelled")

        finally:

            print("Transcription worker stopped")

    # ==========================================
    # PROCESS COMPLETE AUDIO WINDOWS
    # ==========================================

    async def process_available_audio(self):

        while len(self.audio_buffer) >= self.window_samples:

            # Take the oldest complete 3-second segment.
            print("LIVE WINDOW READY:", len(self.audio_buffer))
            window = self.audio_buffer[:self.window_samples].copy()
            print("SENDING WINDOW TO TRANSCRIPTION QUEUE")
            # window = self.audio_buffer[:self.window_samples].copy()

            sample_position = self.buffer_start_sample

            # Remove only the audio already queued.
            self.audio_buffer = self.audio_buffer[
                self.window_samples:
            ]

            self.buffer_start_sample += self.window_samples

            await self.enqueue_audio_window(
                window,
                sample_position
            )

    # ==========================================
    # RECEIVE AUDIO AND CONTROL MESSAGES
    # ==========================================

    async def receive(self, text_data=None, bytes_data=None):
        if text_data:
            print("WS TEXT RECEIVED:", text_data)

        if bytes_data:
            print("WS AUDIO RECEIVED:", len(bytes_data), "bytes")

        # ------------------------------------------
        # CONTROL MESSAGES
        # ------------------------------------------

        if text_data:

            try:

                data = json.loads(text_data)

                if data.get("type") == "start":

                    if self.audio_started:

                        await self.send(text_data=json.dumps({
                            "type": "error",
                            "message": "Recording is already active"
                        }))

                        return

                    sample_rate = int(
                        data.get("sample_rate", 0)
                    )

                    language = data.get("language", "te")

                    if language not in self.SUPPORTED_LANGUAGES:

                        await self.send(text_data=json.dumps({
                            "type": "error",
                            "message": "Unsupported language"
                        }))

                        return

                    if sample_rate not in (44100, 48000):

                        await self.send(text_data=json.dumps({
                            "type": "error",
                            "message": "Unsupported input sample rate"
                        }))

                        return

                    if not self.audio_queue.empty():

                        await self.send(text_data=json.dumps({
                            "type": "error",
                            "message": "Previous audio processing is incomplete"
                        }))

                        return

                    self.sample_rate = sample_rate
                    self.language = language

                    self.reset_audio_state()

                    self.audio_started = True

                    await self.send(text_data=json.dumps({
                        "type": "started",
                        "input_sample_rate": self.sample_rate,
                        "output_sample_rate": self.OUTPUT_SAMPLE_RATE,
                        "window_seconds": self.WINDOW_SECONDS,
                        "language": self.language,
                        "message": "Audio preprocessing started"
                    }))

                elif data.get("type") == "stop":

                    if not self.audio_started:
                        return

                    self.audio_started = False

                    # Process the remaining audio instead of
                    # deleting it when recording stops.

                    remaining_samples = len(self.audio_buffer)

                    minimum_samples = int(
                        self.sample_rate * self.MIN_FINAL_SECONDS
                    )

                    if remaining_samples >= minimum_samples:

                        final_window = self.audio_buffer.copy()

                        sample_position = self.buffer_start_sample

                        await self.enqueue_audio_window(
                            final_window,
                            sample_position
                        )

                    self.audio_buffer = np.array(
                        [],
                        dtype=np.float32
                    )

                    # Wait until every queued segment has finished.
                    await self.audio_queue.join()

                    await self.send(text_data=json.dumps({
                        "type": "summary",
                        "audio_chunks": self.audio_chunks,
                        "total_bytes": self.total_bytes,
                        "total_input_samples": self.total_samples,
                        "message": "All audio segments transcribed successfully"
                    }))

            except (
                ValueError,
                TypeError,
                json.JSONDecodeError
            ) as error:

                await self.send(text_data=json.dumps({
                    "type": "error",
                    "message": str(error)
                }))

        # ------------------------------------------
        # BINARY MICROPHONE AUDIO
        # ------------------------------------------

        if bytes_data:

            if not self.audio_started:
                return

            if len(bytes_data) % 4 != 0:

                await self.send(text_data=json.dumps({
                    "type": "error",
                    "message": "Invalid Float32 audio chunk"
                }))

                return

            samples = np.frombuffer(
                bytes_data,
                dtype="<f4"
            ).copy()

            if not np.all(np.isfinite(samples)):

                await self.send(text_data=json.dumps({
                    "type": "error",
                    "message": "Audio contains invalid samples"
                }))

                return

            self.audio_chunks += 1
            self.total_bytes += len(bytes_data)
            self.total_samples += len(samples)

            # Preserve all incoming samples.
            self.audio_buffer = np.concatenate([
                self.audio_buffer,
                samples
            ])

            # Process every complete 3-second segment.
            await self.process_available_audio()

    # ==========================================
    # DISCONNECT
    # ==========================================

    async def disconnect(self, close_code):

        self.connected = False
        self.audio_started = False

        if hasattr(self, "worker_task"):

            self.worker_task.cancel()

            await asyncio.gather(
                self.worker_task,
                return_exceptions=True
            )

        print(
            f"Audio disconnected. "
            f"Chunks: {self.audio_chunks}, "
            f"Bytes: {self.total_bytes}, "
            f"Samples: {self.total_samples}, "
            f"Close code: {close_code}"
        )
# daphne -p 8001 speect_to_text.asgi:application  