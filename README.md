# Video AI Tools

A collection of AI-powered video and image captioning and classification tools using state-of-the-art transformer models including GIT (Generative Image-to-text Transformer), ViT-GPT2, and MobileNetV2.

## Features

- **Video Captioning**: Generate descriptive captions for video content using the GIT-base-vatex model
- **Image Captioning**: Create natural language descriptions of images using ViT-GPT2
- **Image Classification**: Classify images into categories using MobileNetV2
- **Multiple Interfaces**: Command-line tools, scriptable modules, and JSON output options

## Models Used

- **microsoft/git-base-vatex**: Video captioning model trained on the VATEX dataset
- **nlpconnect/vit-gpt2-image-captioning**: Vision Transformer + GPT-2 for image-to-text generation
- **google/mobilenet_v2_1.0_224**: Efficient image classification model

## Installation

1. Clone the repository:
```bash
git clone https://github.com/stukenov/video-ai-tools.git
cd video-ai-tools
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Video Captioning

#### Basic Usage
```bash
python vidcap.py -v /path/to/video.mp4 -o /path/to/output/
```

#### With JSON Output
```bash
python vidcap-cmd.py -v /path/to/video.mp4 -o /path/to/output/
```

#### Object-Oriented Interface
```bash
python vidcap-online.py -v /path/to/video.mp4 -o /path/to/output/
```

#### Simple Video Caption
```bash
python video-caption.py -v /path/to/video.mp4
```

### Image Captioning

```bash
python img-caption.py -i /path/to/image.jpg
# Or with URL
python img-caption.py -i https://example.com/image.jpg
```

### Image Classification

```bash
python mobilenet.py -i /path/to/image.jpg
# Or with URL
python mobilenet.py -i https://example.com/image.jpg
```

## Tools Description

- **vidcap.py**: Basic video captioning script that saves captions to text files
- **vidcap-cmd.py**: Command-line video captioning with JSON output support
- **vidcap-online.py**: Object-oriented video captioning class for integration
- **video-caption.py**: Simplified video caption generator with console output
- **img-caption.py**: Image captioning using ViT-GPT2 model
- **mobilenet.py**: Image classification using MobileNetV2

## Requirements

- Python 3.7+
- PyTorch
- Transformers (Hugging Face)
- PyAV
- NumPy
- Pillow
- Requests

## How It Works

### Video Captioning
1. Videos are processed by sampling frames at regular intervals
2. Sampled frames are encoded using the GIT vision encoder
3. The transformer decoder generates natural language descriptions
4. Captions are saved to text files or printed to console

### Image Captioning
1. Images are preprocessed and resized to model input dimensions
2. The Vision Transformer extracts visual features
3. GPT-2 decoder generates descriptive text
4. Caption is returned as a string

### Image Classification
1. Images are processed through MobileNetV2 architecture
2. The model outputs probability distributions over 1000 ImageNet classes
3. The most likely class is returned as the prediction

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Microsoft for the GIT model
- Hugging Face for the Transformers library
- Google for MobileNetV2
- The open-source AI community
