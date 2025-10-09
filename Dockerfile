# Dockerfile for Customized QAT All-in-One Runtime Environment
#
# This Dockerfile creates a complete environment for running the customized QAT package
# with all dependencies, examples, and development tools.

FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    wget \
    curl \
    vim \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt /workspace/

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt

# Install development dependencies
RUN pip install \
    pytest>=7.0.0 \
    pytest-cov>=3.0.0 \
    black>=22.0.0 \
    flake8>=4.0.0 \
    mypy>=0.950 \
    jupyter>=1.0.0 \
    notebook>=6.4.0 \
    matplotlib>=3.5.0 \
    tensorboard>=2.10.0

# Copy the entire project
COPY . /workspace/

# Install the package in development mode
RUN pip install -e .

# Create directories for data and outputs
RUN mkdir -p /workspace/data /workspace/outputs

# Expose Jupyter notebook port
EXPOSE 8888

# Expose TensorBoard port
EXPOSE 6006

# Set up Jupyter notebook configuration
RUN jupyter notebook --generate-config && \
    echo "c.NotebookApp.ip = '0.0.0.0'" >> ~/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.open_browser = False" >> ~/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.token = ''" >> ~/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.password = ''" >> ~/.jupyter/jupyter_notebook_config.py

# Create a startup script
RUN echo '#!/bin/bash\n\
echo "========================================"\n\
echo "Customized QAT Development Environment"\n\
echo "========================================"\n\
echo ""\n\
echo "Available commands:"\n\
echo "  - Run tests:              pytest tests/ -v"\n\
echo "  - Run example:            python examples/resnet18_mnist.py --help"\n\
echo "  - Start Jupyter:          jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root"\n\
echo "  - Start TensorBoard:      tensorboard --logdir=outputs --bind_all"\n\
echo ""\n\
echo "To get started, try:"\n\
echo "  pytest tests/ -v"\n\
echo ""\n\
exec "$@"\n\
' > /entrypoint.sh && chmod +x /entrypoint.sh

# Set entrypoint
ENTRYPOINT ["/entrypoint.sh"]

# Default command
CMD ["/bin/bash"]

# Labels
LABEL maintainer="your.email@example.com" \
      description="All-in-one runtime environment for Customized QAT package" \
      version="0.1.0"

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import customized_qat; print('OK')" || exit 1
