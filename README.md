# ML Fitting

A machine learning project for fitting and classifying data using AI/ML techniques.

## Project Structure

```
mlfitting/
├── src/                    # Main source code
│   └── mlfitting/         # Package code
├── data/                  # Data files (not tracked in git)
│   ├── raw/               # Raw data
│   ├── processed/         # Processed data
│   └── external/          # External data sources
├── models/                 # Saved models (not tracked in git)
├── notebooks/              # Jupyter notebooks for exploration
├── scripts/                # Utility scripts
├── tests/                  # Unit tests
├── examples/               # Example scripts
├── config/                 # Configuration files
├── logs/                   # Log files
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker configuration
├── docker-compose.yml      # Docker Compose configuration
└── README.md              # This file
```

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

Run the example script to see the project in action:
```bash
python examples/example_usage.py
```

This will:
- Generate sample classification data
- Train a Random Forest model
- Evaluate the model
- Save the trained model

## Development

Run tests:
```bash
pytest
```

Format code:
```bash
black src/
```

Run the API server locally:
```bash
uvicorn src.mlfitting.api:app --reload
```

Or use the Makefile:
```bash
make run-api
```

## Cloud Deployment

This project is structured to be deployed to AWS or other cloud services. Key considerations:

- **Containerization**: Use Docker for consistent environments
- **Model Serving**: FastAPI endpoints for model inference
- **Scalability**: Designed to handle large-scale data processing
- **Configuration**: Environment-based configuration for different deployment stages

### AWS Deployment Options

1. **AWS Lambda**: For serverless inference
2. **AWS SageMaker**: For training and deployment
3. **ECS/Fargate**: For containerized deployments
4. **EC2**: For traditional VM-based deployments

### Docker Deployment

Build and run using Docker:
```bash
docker build -t mlfitting:latest .
docker run -p 8000:8000 mlfitting:latest
```

Or use Docker Compose:
```bash
docker-compose up
```

The API will be available at `http://localhost:8000`

## License

[Add your license here]

