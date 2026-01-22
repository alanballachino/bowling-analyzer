# Bowling Shot Analyzer

A professional video analysis application for bowling shot analysis using computer vision and machine learning.

## Features

- **Video Ingestion**: Support for multiple video formats (MP4, AVI, MOV, MKV)
- **Pose Estimation**: Track bowler's body movements using MediaPipe
- **Ball Tracking**: Detect and track bowling ball trajectory with bounding boxes
- **Shot Analysis**: Analyze approach, release point, ball speed, and form
- **REST API**: FastAPI-based API for integration
- **CLI Interface**: Command-line tool for batch processing

## Similar Software

This application provides functionality similar to:
- **Dartfish**: Professional sports video analysis
- **Kinovea**: Open-source motion analysis software
- **Coach's Eye**: Mobile video analysis app
- **Hudl**: Sports video analysis platform

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install -r requirements-dev.txt
```

## Usage

### CLI

```bash
# Analyze a single video
python -m bowling_analyzer analyze path/to/video.mp4

# Analyze with specific output format
python -m bowling_analyzer analyze path/to/video.mp4 --output json --save-annotated

# Start the API server
python -m bowling_analyzer serve --host 0.0.0.0 --port 8000
```

### Python API

```python
from bowling_analyzer import BowlingAnalyzer

analyzer = BowlingAnalyzer()
results = analyzer.analyze_video("path/to/video.mp4")

print(f"Ball Speed: {results.ball_metrics.average_speed_mph} mph")
print(f"Release Angle: {results.release_metrics.release_angle} degrees")
```

### REST API

```bash
# Upload and analyze video
curl -X POST "http://localhost:8000/api/v1/analyze" \
  -F "video=@bowling_video.mp4"

# Get analysis results
curl "http://localhost:8000/api/v1/results/{analysis_id}"
```

## Project Structure

```
bowling_analyzer/
├── __init__.py
├── __main__.py           # CLI entry point
├── api/                  # FastAPI REST API
│   ├── __init__.py
│   ├── app.py
│   ├── routes/
│   └── models/
├── core/                 # Core analysis logic
│   ├── __init__.py
│   ├── analyzer.py       # Main analyzer orchestrator
│   ├── video_processor.py
│   ├── pose_tracker.py
│   ├── ball_tracker.py
│   └── shot_analyzer.py
├── models/               # Data models
│   ├── __init__.py
│   ├── frame.py
│   ├── pose.py
│   ├── tracking.py
│   └── analysis.py
├── utils/               # Utilities
│   ├── __init__.py
│   ├── video_utils.py
│   └── visualization.py
└── config/              # Configuration
    ├── __init__.py
    └── settings.py
```

## Configuration

Configuration can be done via environment variables or a `.env` file:

```env
# Video Processing
MAX_VIDEO_SIZE_MB=500
SUPPORTED_FORMATS=mp4,avi,mov,mkv

# Analysis Settings
POSE_CONFIDENCE_THRESHOLD=0.5
BALL_DETECTION_CONFIDENCE=0.6

# API Settings
API_HOST=0.0.0.0
API_PORT=8000
```

## Analysis Metrics

### Pose Metrics
- Approach footwork timing
- Body position throughout delivery
- Arm swing arc and timing
- Release point position
- Follow-through analysis

### Ball Metrics
- Ball speed (instantaneous and average)
- Ball trajectory/path
- Release angle
- Rev rate estimation

### Form Analysis
- Balance assessment
- Timing consistency
- Alignment analysis

## Development

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=bowling_analyzer

# Type checking
mypy bowling_analyzer

# Linting
ruff check bowling_analyzer

# Format code
ruff format bowling_analyzer
```

## License

MIT License
