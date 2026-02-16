import argparse
from transformers import VisionEncoderDecoderModel, AutoTokenizer, AutoImageProcessor
from PIL import Image
import requests
from io import BytesIO

model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
processor = AutoImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")

def caption_image(image_path_or_url):
    """
    Generate a caption for an image.
    Args:
        image_path_or_url: Path to local image file or URL.
    Returns:
        Generated caption as a string.
    """
    # Load image
    if image_path_or_url.startswith('http://') or image_path_or_url.startswith('https://'):
        response = requests.get(image_path_or_url)
        img = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        img = Image.open(image_path_or_url).convert("RGB")

    # Preprocess the image
    pixel_values = processor(images=img, return_tensors="pt").pixel_values

    # Generate caption
    outputs = model.generate(pixel_values)
    caption = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return caption

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate captions for images')
    parser.add_argument('-i', '--image', help='Path or URL to the image file', required=True)
    args = parser.parse_args()

    caption = caption_image(args.image)
    print("Generated caption:", caption)
