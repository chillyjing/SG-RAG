import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

with open('train_unbiased_vg_mamba_all5.log', 'r') as f:
    result = []
    for line in f.readlines():
        if 'R@100' in line:
            result.append(float(line.strip().replace('R@100: ', '')))

    
plt.plot(list(range(1, len(result)+1)), gaussian_filter1d(result, sigma=2))

# 添加标题和标签
plt.xlabel('epoch',fontsize=15)
plt.ylabel('R@100', fontsize=15)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.tight_layout()

# 显示图表
plt.savefig('1.jpg')
