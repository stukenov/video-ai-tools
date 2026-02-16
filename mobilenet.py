import argparse
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import requests

def classify_image(image_path_or_url):
    """
    Classify an image using MobileNetV2.
    Args:
        image_path_or_url: Path to local image file or URL.
    Returns:
        Predicted class label as a string.
    """
    # Load image
    if image_path_or_url.startswith('http://') or image_path_or_url.startswith('https://'):
        response = requests.get(image_path_or_url, stream=True)
        image = Image.open(response.raw)
    else:
        image = Image.open(image_path_or_url)

    processor = AutoImageProcessor.from_pretrained("google/mobilenet_v2_1.0_224")
    model = AutoModelForImageClassification.from_pretrained("google/mobilenet_v2_1.0_224")

    inputs = processor(images=image, return_tensors="pt")
    outputs = model(**inputs)

    predicted_class_idx = outputs.logits.argmax(-1).item()
    return model.config.id2label[predicted_class_idx]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Classify images using MobileNetV2')
    parser.add_argument('-i', '--image', help='Path or URL to the image file', required=True)
    args = parser.parse_args()

    predicted_class = classify_image(args.image)
    print("Predicted class:", predicted_class)
