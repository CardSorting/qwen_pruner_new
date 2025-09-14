# Docker Guide for Refactored SDXL Pruner

## 🚀 **Quick Start**

### **1. Build the Docker Image**
```bash
# Make build script executable and run
chmod +x build_refactored_docker.sh
./build_refactored_docker.sh
```

### **2. Run with GPU Support (Recommended)**
```bash
# Create directories for models and output
mkdir -p models output cache notebooks

# Run with GPU support
docker run --gpus all -it --rm \
  -p 8888:8888 \
  -v $(pwd)/models:/app/model \
  -v $(pwd)/output:/app/output \
  -v $(pwd)/cache:/cache \
  -v $(pwd)/notebooks:/app/notebooks \
  sdxl-pruner-refactored:latest
```

### **3. Access Jupyter Lab**
Open your browser to: `http://localhost:8888`

## 🔧 **Configuration Options**

### **Available Configurations**
- **`ultra_aggressive`**: Maximum performance (32GB+ RAM, 16+ cores)
- **`optimized`**: Balanced performance (24GB+ RAM, 12+ cores)  
- **`balanced`**: Good performance (16GB+ RAM, 8+ cores)
- **`conservative`**: Maximum stability (8GB+ RAM, 4+ cores)

### **Example Commands**
```bash
# Ultra-aggressive processing
docker run --gpus all -it --rm \
  -v $(pwd)/models:/app/model \
  -v $(pwd)/output:/app/output \
  sdxl-pruner-refactored:latest \
  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config ultra_aggressive

# Optimized processing with analysis
docker run --gpus all -it --rm \
  -v $(pwd)/models:/app/model \
  -v $(pwd)/output:/app/output \
  sdxl-pruner-refactored:latest \
  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config optimized --analyze_only

# Conservative processing
docker run --gpus all -it --rm \
  -v $(pwd)/models:/app/model \
  -v $(pwd)/output:/app/output \
  sdxl-pruner-refactored:latest \
  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config conservative
```

## 🐳 **Docker Compose Usage**

### **1. Start with Docker Compose**
```bash
# Start the main service
docker-compose -f docker-compose.refactored.yml up -d

# Start with Jupyter Lab service
docker-compose -f docker-compose.refactored.yml --profile jupyter up -d
```

### **2. Access Services**
- **Main service**: `http://localhost:8888`
- **Jupyter Lab service**: `http://localhost:8889`

### **3. Stop Services**
```bash
docker-compose -f docker-compose.refactored.yml down
```

## ⚙️ **Environment Variables**

### **Performance Tuning**
```bash
docker run --gpus all -it --rm \
  -e OMP_NUM_THREADS=16 \
  -e MKL_NUM_THREADS=16 \
  -e NUMEXPR_NUM_THREADS=16 \
  -e OPENBLAS_NUM_THREADS=16 \
  -p 8888:8888 \
  sdxl-pruner-refactored:latest
```

### **CUDA Configuration**
```bash
docker run --gpus all -it --rm \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" \
  -e FORCE_CUDA=1 \
  -p 8888:8888 \
  sdxl-pruner-refactored:latest
```

## 📁 **Volume Mounts**

### **Required Directories**
```bash
# Create required directories
mkdir -p models output cache notebooks

# Directory structure:
# models/     - Place your SDXL models here (.safetensors files)
# output/     - Optimized models will be saved here
# cache/      - Model cache and temporary files
# notebooks/  - Jupyter notebooks for interactive development
```

### **Volume Mount Examples**
```bash
# Basic volume mounts
-v $(pwd)/models:/app/model:ro          # Read-only models
-v $(pwd)/output:/app/output:rw         # Read-write output
-v $(pwd)/cache:/cache:rw               # Read-write cache
-v $(pwd)/notebooks:/app/notebooks:rw   # Read-write notebooks

# Custom paths
-v /path/to/your/models:/app/model:ro
-v /path/to/your/output:/app/output:rw
```

## 🚀 **Advanced Usage**

### **1. Run Specific Commands**
```bash
# List available presets
docker run --gpus all -it --rm \
  -v $(pwd)/models:/app/model \
  sdxl-pruner-refactored:latest \
  python sdxl_pruner_refactored.py --list_presets

# Analyze model structure
docker run --gpus all -it --rm \
  -v $(pwd)/models:/app/model \
  sdxl-pruner-refactored:latest \
  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --analyze_only --config optimized
```

### **2. Interactive Development**
```bash
# Run container in background
docker run --gpus all -d --name sdxl-pruner \
  -p 8888:8888 \
  -v $(pwd)/models:/app/model \
  -v $(pwd)/output:/app/output \
  -v $(pwd)/cache:/cache \
  -v $(pwd)/notebooks:/app/notebooks \
  sdxl-pruner-refactored:latest

# Access container shell
docker exec -it sdxl-pruner bash

# Run commands inside container
docker exec -it sdxl-pruner python sdxl_pruner_refactored.py --help
```

### **3. Resource Limits**
```bash
# Limit memory usage
docker run --gpus all --memory=32g --memory-swap=64g -it --rm \
  -p 8888:8888 \
  sdxl-pruner-refactored:latest

# Limit CPU usage
docker run --gpus all --cpus=16 -it --rm \
  -p 8888:8888 \
  sdxl-pruner-refactored:latest
```

## 🔍 **Troubleshooting**

### **1. GPU Issues**
```bash
# Check if NVIDIA Docker runtime is available
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi

# Run without GPU (CPU only)
docker run -it --rm -p 8888:8888 sdxl-pruner-refactored:latest
```

### **2. Memory Issues**
```bash
# Use conservative configuration
docker run --gpus all -it --rm \
  -v $(pwd)/models:/app/model \
  -v $(pwd)/output:/app/output \
  sdxl-pruner-refactored:latest \
  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config conservative
```

### **3. Permission Issues**
```bash
# Fix volume permissions
sudo chown -R $USER:$USER models output cache notebooks
chmod -R 755 models output cache notebooks
```

### **4. Container Health Check**
```bash
# Check container health
docker ps
docker logs sdxl-pruner-refactored

# Check CUDA availability inside container
docker exec sdxl-pruner-refactored python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## 📊 **Performance Monitoring**

### **1. Monitor Resource Usage**
```bash
# Monitor container resources
docker stats sdxl-pruner-refactored

# Monitor GPU usage
nvidia-smi
```

### **2. Performance Metrics**
The refactored system provides detailed performance metrics:
- **Performance Score**: 0-100 rating
- **Throughput**: Tensors processed per second
- **Memory Efficiency**: Memory utilization efficiency
- **Processing Time**: Total optimization time

### **3. Log Analysis**
```bash
# View container logs
docker logs -f sdxl-pruner-refactored

# View specific log patterns
docker logs sdxl-pruner-refactored 2>&1 | grep "Performance"
docker logs sdxl-pruner-refactored 2>&1 | grep "Memory"
```

## 🎯 **Best Practices**

### **1. Model Management**
- Place models in the `models/` directory
- Use `.safetensors` format for best compatibility
- Ensure sufficient disk space for output models

### **2. Resource Optimization**
- Use `ultra_aggressive` config only with high-end hardware
- Use `conservative` config for limited resources
- Monitor memory usage during processing

### **3. Development Workflow**
- Use Jupyter Lab for interactive development
- Save notebooks in the `notebooks/` directory
- Use version control for your optimization scripts

### **4. Production Deployment**
- Use Docker Compose for production deployments
- Set appropriate resource limits
- Monitor container health and performance
- Use persistent volumes for important data

## 🔧 **Customization**

### **1. Custom Dockerfile**
```dockerfile
# Extend the base image
FROM sdxl-pruner-refactored:latest

# Add custom dependencies
RUN pip install your-custom-package

# Add custom scripts
COPY your-script.py /app/
```

### **2. Custom Configuration**
```python
# Create custom optimization config
from optimization_config import OptimizationConfig

custom_config = OptimizationConfig(
    memory_budget_gb=20.0,
    max_workers=10,
    enable_aggressive_optimization=True
)
```

### **3. Custom Startup Script**
```bash
# Create custom startup script
#!/bin/bash
echo "Custom startup script"
python your-custom-script.py
./startup_refactored.sh
```

## 📚 **Additional Resources**

- **README.md**: Complete usage guide
- **REFACTORING_SUMMARY.md**: Architecture details
- **AGGRESSIVE_CHUNKING_SUMMARY.md**: Performance optimizations
- **Docker Hub**: [Link to Docker Hub repository]
- **GitHub**: [Link to GitHub repository]

## 🆘 **Support**

For issues and questions:
1. Check the troubleshooting section above
2. Review the logs: `docker logs sdxl-pruner-refactored`
3. Check system resources: `docker stats sdxl-pruner-refactored`
4. Verify GPU availability: `nvidia-smi`
5. Create an issue on GitHub with detailed information
