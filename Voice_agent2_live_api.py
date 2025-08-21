import os
from dotenv import load_dotenv

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import (
    cartesia,
    deepgram,
    silero,
    google
)
from livekit.plugins.turn_detector.multilingual import MultilingualModel

import cv2
import numpy as np
from PIL import Image
import io

load_dotenv()

class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a helpful multimodal voice AI assistant.")

    async def on_video_track_published(self, participant, video_track, session):
        """
        Called when a video track is published by any participant.
        """
        print(f"Video track published by {participant.identity}")
        await process_video_frames(video_track, session.llm)

async def process_video_frames(video_track, llm):
    """
    Extract frames from the video track and send as images to Gemini.
    """
    async for frame in video_track.frames():
        # Convert frame to image (assuming frame is a numpy array)
        img = Image.fromarray(frame)
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        buf.seek(0)
        image_bytes = buf.read()

        # Send image to Gemini
        response = await llm.generate_reply(
            prompt="Describe the image.",
            images=[image_bytes],  # Gemini expects images as bytes
        )
        # Handle response (log, send to frontend, etc.)
        print("Gemini response:", response.text)

async def entrypoint(ctx: agents.JobContext):
    room_name = "voice_assistant_room"
    print(f"Backend joining room: {room_name}")

    session = AgentSession(
        stt=deepgram.STT(model="nova-3", language="multi"),
        llm=google.beta.realtime.RealtimeModel(
            model="gemini-2.0-flash-live-001",
            voice="Puck",
            temperature=0.8,
            instructions="You are a helpful multimodal assistant.",
            modalities=["TEXT", "AUDIO"],  # Only TEXT and AUDIO for live, images for frames
            api_key=os.getenv("GOOGLE_API_KEY"),
            language="en-US",
        ),
        tts=cartesia.TTS(model="sonic-2", voice="f786b574-daa5-4673-aa0c-cbe3e8534c02"),
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    await session.start(
        room=room_name,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            video_enabled=True,
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )

if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint, initialize_process_timeout=120.0))
