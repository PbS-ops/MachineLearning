from pathlib import Path
import numpy as np
import torch
import cv2
from unet_model import UNet

if __name__ == '__main__':
    # 选择设备，有cuda用cuda，没有就用cpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 加载网络，图片单通道，分类为1。
    net = UNet(n_channels=1, n_classes=1)
    # 将网络拷贝到deivce中
    net.to(device=device)
    # 加载模型参数
    net.load_state_dict(torch.load(Path(__file__).parent / 'best_model.pth', map_location=device))
    # 测试模式
    net.eval()
    # 读取所有图片路径
    tests_path = list(Path(__file__).parent.glob('data/test/*.png'))
    res_dir = Path(__file__).parent / 'data/result'
    res_dir.mkdir(exist_ok=True)
    # 遍历所有图片
    for test_path in tests_path:
        # 保存结果地址
        save_res_path = res_dir / (test_path.stem + '_res.png')
        # 读取图片
        img = cv2.imread(test_path)
        # 转为灰度图
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        # 转为batch为1，通道为1，大小为512*512的数组
        img = img.reshape(1, 1, img.shape[0], img.shape[1])
        # 转为tensor
        img_tensor = torch.from_numpy(img)
        # 将tensor拷贝到device中，只用cpu就是拷贝到cpu中，用cuda就是拷贝到cuda中。
        img_tensor = img_tensor.to(device=device, dtype=torch.float32)
        # 预测
        pred = net(img_tensor)
        # 提取结果
        pred = torch.sigmoid(pred)[0, 0].detach().cpu().numpy()
        # 处理结果
        pred = (pred >= 0.5).astype(np.uint8) * 255
        # 保存图片
        cv2.imwrite(save_res_path, pred)