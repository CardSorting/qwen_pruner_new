# Jupyter Access Guide for SDXL Pruner Containers

## Overview

All SDXL Pruner Docker containers now support both **SDXL Pruner** (default) and **Jupyter Notebook** access. You can choose which one to start using environment variables.

## 🚀 **Default Behavior (SDXL Pruner)**

By default, containers start with the SDXL pruner interface:

```bash
# Default startup - shows SDXL presets
docker run your-sdxl-pruner-image
```

**Output:**
```
🚀 SDXL Pruner Container Starting...
==================================
🎯 SDXL Pruner - Available Presets:
==================================
📋 SDXL_CONSERVATIVE
   🎯 CONSERVATIVE: Maximum quality preservation...
```

## 📓 **Accessing Jupyter Notebook**

To start Jupyter instead of the SDXL pruner, set the `START_JUPYTER` environment variable:

### **Method 1: Docker Run with Environment Variable**
```bash
# Start container with Jupyter
docker run -e START_JUPYTER=true -p 8888:8888 your-sdxl-pruner-image
```

### **Method 2: Docker Compose**
```yaml
version: '3.8'
services:
  sdxl-pruner:
    image: your-sdxl-pruner-image
    environment:
      - START_JUPYTER=true
    ports:
      - "8888:8888"
    volumes:
      - ./models:/app/models
      - ./output:/app/output
```

### **Method 3: Existing Container**
```bash
# If container is already running, restart with Jupyter
docker run -e START_JUPYTER=true -p 8888:8888 your-sdxl-pruner-image
```

## 🌐 **Accessing Jupyter**

Once started with `START_JUPYTER=true`:

1. **Open your browser** to: `http://localhost:8888`
2. **No token required** - configured for easy access
3. **No password required** - configured for easy access

## 📁 **Available Dockerfiles**

| Dockerfile | Startup Script | Jupyter Config |
|------------|----------------|----------------|
| `Dockerfile` | `startup.sh` | `/root/.jupyter/` |
| `Dockerfile.dockerhub` | `startup_dockerhub.sh` | `/home/appuser/.jupyter/` |
| `Dockerfile.blackwell` | `startup_blackwell.sh` | `/home/appuser/.jupyter/` |
| `Dockerfile.ultra_fast` | `startup_ultra_fast.sh` | Basic Jupyter setup |

## 🔧 **Usage Examples**

### **Example 1: Default SDXL Pruner**
```bash
# Build and run with default SDXL pruner
docker build -t sdxl-pruner .
docker run sdxl-pruner
```

### **Example 2: Jupyter Access**
```bash
# Build and run with Jupyter
docker build -t sdxl-pruner .
docker run -e START_JUPYTER=true -p 8888:8888 sdxl-pruner
```

### **Example 3: Interactive Development**
```bash
# Run with Jupyter and mount volumes for development
docker run -e START_JUPYTER=true -p 8888:8888 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/output:/app/output \
  -v $(pwd):/app/workspace \
  sdxl-pruner
```

## 📝 **Jupyter Features**

### **Pre-configured Settings:**
- ✅ **No token required** - Easy access
- ✅ **No password required** - Easy access  
- ✅ **Remote access enabled** - Works from host machine
- ✅ **Root access** (where applicable) - Full permissions
- ✅ **Port 8888** - Standard Jupyter port

### **Available in Jupyter:**
- 📁 **SDXL Pruner code** - All Python files available
- 📁 **Model files** - Access to `/app/models/`
- 📁 **Output directory** - Access to `/app/output/`
- 🐍 **Python environment** - All dependencies installed
- 🎯 **SDXL presets** - All configuration available

## 🛠 **Development Workflow**

### **1. Start with Jupyter for Development:**
```bash
docker run -e START_JUPYTER=true -p 8888:8888 \
  -v $(pwd):/app/workspace \
  sdxl-pruner
```

### **2. Access Jupyter at:** `http://localhost:8888`

### **3. Create/Edit Notebooks:**
```python
# Example notebook cell
from sdxl_pruner import SDXLPruner
from sdxl_config import create_sdxl_presets

# Initialize pruner
pruner = SDXLPruner("/app/models/your-model")

# Get presets
presets = create_sdxl_presets()
config = presets['sdxl_balanced']

# Run pruning
result = pruner.prune_model(config, "/app/output/pruned-model")
```

### **4. Switch to Production Mode:**
```bash
# Restart without Jupyter for production
docker run sdxl-pruner
```

## 🔍 **Troubleshooting**

### **Jupyter Not Starting:**
```bash
# Check if environment variable is set
docker run -e START_JUPYTER=true -p 8888:8888 sdxl-pruner

# Check container logs
docker logs <container-id>
```

### **Port Already in Use:**
```bash
# Use different port
docker run -e START_JUPYTER=true -p 8889:8888 sdxl-pruner
# Then access: http://localhost:8889
```

### **Permission Issues:**
```bash
# Run with proper user permissions
docker run -e START_JUPYTER=true -p 8888:8888 \
  --user $(id -u):$(id -g) \
  sdxl-pruner
```

## 📋 **Quick Reference**

| Command | Purpose |
|---------|---------|
| `docker run sdxl-pruner` | Start with SDXL pruner (default) |
| `docker run -e START_JUPYTER=true -p 8888:8888 sdxl-pruner` | Start with Jupyter |
| `http://localhost:8888` | Access Jupyter interface |
| `python sdxl_pruner.py --list_presets` | Show SDXL presets in Jupyter |

## 🎉 **Benefits**

✅ **Flexible Access** - Choose between SDXL pruner or Jupyter  
✅ **Easy Development** - Jupyter for interactive development  
✅ **Production Ready** - SDXL pruner for production use  
✅ **No Configuration** - Works out of the box  
✅ **Secure** - No tokens/passwords required for local development  

Both interfaces are now available in all SDXL Pruner containers!
