## 📋 运行环境
* **操作系统**: Windows 10/11
* **Python 版本**: `3.9.x`
* **计算平台**: CPU或NVIDIA GPU (支持 CUDA 11.8)

以下是用NVIDIA GPU运行时的版本：
安装时请保持版本相同
* **CUDA Toolkit**: `v11.8` 
* **cuDNN**: `v8.9.x` (需手动将 `bin`, `include`, `lib` 文件覆盖至 CUDA 安装目录)

---

## 📦 核心库版本

请确保使用以下版本的库，以获得最佳的兼容性和性能：
paddlepaddle-gpu            2.6.2
paddleocr                         2.10.0
opencv-contrib-python     4.12.0.88
opencv-python                 4.12.0.88
numpy                             2.0.2

**安装命令：**

```powershell
pip install paddlepaddle-gpu==2.6.0.post118 -f https://www.paddlepaddle.org.cn/whl/windows/mkl/avx/stable.html
pip install paddleocr==2.10.0 opencv-python==4.12.0.88 numpy==2.0.2 pandas openpyxl

```
请注意！！！若没有NVIDIA显卡时：
**安装命令：**

```powershell
pip install paddlepaddle==2.6.0.post118 -f https://www.paddlepaddle.org.cn/whl/windows/mkl/avx/stable.html
pip install paddleocr==2.10.0 opencv-python==4.12.0.88 numpy==2.0.2 pandas openpyxl

---

## 🚀 在其它 .py 文件中的调用方法

程序输入：带车牌的照片
输出：车牌号、车牌类型、置信度
！！！！请注意输入的图片路径中不能有中文

主程序调用示例
```python
from license_plate_engine import get_license_plate_info

image_path = "h:/车牌识别/test_car.jpg"
result = get_license_plate_info(image_path)

if result:
    number, score, p_type = result
    print(f"检测到车牌: {number}")
    print(f"号牌类型: {p_type}")
    print(f"识别信心: {score:.4f}")
else:
    print("未检测到有效车牌")
