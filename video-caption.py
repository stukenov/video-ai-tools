import argparse
import av
import numpy as np
import requests
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

processor = AutoProcessor.from_pretrained("microsoft/git-base-vatex")
model = AutoModelForCausalLM.from_pretrained("microsoft/git-base-vatex")

np.random.seed(45)  # Set seed for reproducibility

def read_video_pyav(container, indices):
    """
    Decode the video with PyAV decoder.
    Args:
        container: PyAV container.
        indices: List of frame indices to decode.
    Returns:
        Numpy array of decoded frames of shape (num_frames, height, width, 3).
    """
    frames = [frame for i, frame in enumerate(container.decode(video=0))
              if i in indices and i <= indices[-1]]
    return np.stack([x.to_ndarray(format="rgb24") for x in frames])

def sample_frame_indices(clip_len, frame_sample_rate, seg_len):
    """
    Sample a given number of frame indices from the video.
    Args:
        clip_len: Total number of frames to sample.
        frame_sample_rate: Sample every n-th frame.
        seg_len: Maximum allowed index of sample's last frame.
    Returns:
        List of sampled frame indices.
    """
    converted_len = int(clip_len * frame_sample_rate)
    end_idx = np.random.randint(converted_len, seg_len)
    start_idx = end_idx - converted_len
    indices = np.linspace(start_idx, end_idx, num=clip_len, dtype=np.int64)
    return indices

def caption_video(video_path):
    """
    Generate a caption for a video file.
    Args:
        video_path: Path to the video file.
    Returns:
        Generated caption as a string.
    """
    # Open video
    container = av.open(video_path)

    # Sample frames
    num_frames = model.config.num_image_with_embedding
    indices = sample_frame_indices(
        clip_len=num_frames, frame_sample_rate=4, seg_len=container.streams.video[0].frames
    )
    frames = read_video_pyav(container, indices)

    pixel_values = processor(images=frames, return_tensors="pt").pixel_values

    generated_ids = model.generate(pixel_values=pixel_values, max_length=50)

    caption = processor.batch_decode(generated_ids, skip_special_tokens=True)
    return caption[0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate captions for video files')
    parser.add_argument('-v', '--video', help='Path to the video file', required=True)
    args = parser.parse_args()

    caption = caption_video(args.video)
    print("Generated caption:", caption)
