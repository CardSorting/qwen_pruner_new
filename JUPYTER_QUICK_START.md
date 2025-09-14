# Jupyter Quick Start Guide

## 🚀 **Default Behavior (SDXL Pruner)**
```bash
# Default startup - shows SDXL presets
docker run your-sdxl-pruner-image
```

## 📓 **Access Jupyter Notebook**
```bash
# Start with Jupyter instead
docker run -e START_JUPYTER=true -p 8888:8888 your-sdxl-pruner-image
```

Then open: **http://localhost:8888**

## 🔧 **Available Dockerfiles**

| Dockerfile | Default | With Jupyter |
|------------|---------|--------------|
| `Dockerfile` | SDXL Pruner | `-e START_JUPYTER=true` |
| `Dockerfile.dockerhub` | SDXL Pruner | `-e START_JUPYTER=true` |
| `Dockerfile.blackwell` | SDXL Pruner | `-e START_JUPYTER=true` |
| `Dockerfile.ultra_fast` | SDXL Pruner | `-e START_JUPYTER=true` |

## 📝 **Jupyter Features**
- ✅ **No token required** - Easy access
- ✅ **No password required** - Easy access  
- ✅ **All SDXL code available** - Full development environment
- ✅ **Port 8888** - Standard Jupyter port

## 🎯 **Usage Examples**

### **Development with Jupyter:**
```bash
docker run -e START_JUPYTER=true -p 8888:8888 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/output:/app/output \
  your-sdxl-pruner-image
```

### **Production with SDXL Pruner:**
```bash
docker run your-sdxl-pruner-image
```

## 🎉 **Result**
✅ **Both interfaces available** - Choose what you need  
✅ **Easy switching** - Just change environment variable  
✅ **No configuration** - Works out of the box  
✅ **Full functionality** - Complete SDXL pruner in both modes
