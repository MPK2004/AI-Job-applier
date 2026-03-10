FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (build tools + LaTeX for PDF resume compilation)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    texlive-latex-base \
    texlive-latex-extra \
    texlive-fonts-recommended \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (avoids downloading ~2GB CUDA version)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install Playwright chromium with all system dependencies
RUN playwright install --with-deps chromium

# Copy source code
COPY . .

# Create storage directories
RUN mkdir -p storage/resumes storage/cover_letters

CMD ["python", "main.py"]
