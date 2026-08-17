# Use an official lightweight Python image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Create and set the working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
# We expect to be run from the parent directory of judge/ during build
# OR we copy everything and assume the current dir is the repo root.
COPY . /app/judge/

# Expose the API port
EXPOSE 8000

# Default command to run the server
CMD ["uvicorn", "judge.server.server:app", "--host", "0.0.0.0", "--port", "8000"]
