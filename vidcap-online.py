import argparse
import av
import numpy as np
from transformers import AutoProcessor, AutoModelForCausalLM
import os

class VideoCaptioner:
    def __init__(self):
        self.processor = AutoProcessor.from_pretrained("microsoft/git-base-vatex")
        self.model = AutoModelForCausalLM.from_pretrained("microsoft/git-base-vatex")
        np.random.seed(45)  # set seed for reproducability

    def read_video_pyav(self, container, indices):
        frames = []
        container.seek(0)
        start_index = indices[0]
        end_index = indices[-1]
        for i, frame in enumerate(container.decode(video=0)):
            if i > end_index:
                break
            if i >= start_index and i in indices:
                frames.append(frame)
        return np.stack([x.to_ndarray(format="rgb24") for x in frames])

    def sample_frame_indices(self, clip_len, frame_sample_rate, seg_len):
        converted_len = int(clip_len * frame_sample_rate)
        end_idx = np.random.randint(converted_len, seg_len)
        start_idx = end_idx - converted_len
        indices = np.linspace(start_idx, end_idx, num=clip_len)
        indices = np.clip(indices, start_idx, end_idx - 1).astype(np.int64)
        return indices

    def process_video(self, video_file, output_dir):
        # open video
        container = av.open(video_file)

        # sample frames
        num_frames = self.model.config.num_image_with_embedding
        indices = self.sample_frame_indices(
            clip_len=num_frames, frame_sample_rate=4, seg_len=container.streams.video[0].frames
        )
        frames = self.read_video_pyav(container, indices)

        pixel_values = self.processor(images=list(frames), return_tensors="pt").pixel_values

        # Increase the max_length to generate more detailed captions
        generated_ids = self.model.generate(pixel_values=pixel_values, max_length=2048)

        # Save the generated caption to a text file
        video_name = os.path.splitext(os.path.basename(video_file))[0]
        caption_file = os.path.join(output_dir, f"{video_name}.txt")
        with open(caption_file, 'w') as f:
            f.write(self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-v', '--video', help='Path to the video file', required=True)
    parser.add_argument('-o', '--output', help='Path to the output directory', required=True)
    args = parser.parse_args()

    captioner = VideoCaptioner()
    captioner.process_video(args.video, args.output)
