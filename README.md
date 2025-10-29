# Video Analysis Dashboard with CLIP and TimeSformer

A real-time video analysis system that combines CLIP embeddings and TimeSformer for temporal video understanding, integrated with Mistral LLM for natural language descriptions.

## Features

- Real-time video capture and analysis
- Multi-modal processing with CLIP and TimeSformer
- LLM-powered scene description using Mistral
- Web dashboard for visualization
- Temporal scene understanding

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- Webcam
- [Ollama](https://ollama.ai/) with Mistral model installed

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd clip_projector_fused_v11
```

2. Create and activate virtual environment:
```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Start Ollama with Mistral model:
```bash
ollama run mistral
```

## Usage

1. Start the web dashboard:
```bash
python dashboard.py
```

2. Open your browser and navigate to:
```
http://localhost:5000
```

3. For temporal analysis (video snippet mode):
```bash
python temporal_prompt.py
```

## Project Structure

- `dashboard.py` - Web interface for real-time analysis
- `prompt.py` - Core video analysis with CLIP
- `temporal_prompt.py` - Extended analysis with TimeSformer
- `timesformer_mistral.py` - TimeSformer integration test
- `templates/` - Web dashboard templates

## Models

- CLIP: Vision embedding extraction
- TimeSformer: Temporal video understanding
- Mistral (via Ollama): Natural language processing

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request