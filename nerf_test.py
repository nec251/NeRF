#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Сравнение loss-функций (L1, L2, Huber) для depth supervision в NeRF.
Датасет: split_allview_npy.tar (LLFF формат с разреженными depth)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
import os
import imageio
import tarfile
import sys
import gc

# ----------------------------- Настройки -----------------------------
SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Параметры обучения - УСТАНОВЛЕНО 10000 ЭПОХ
NUM_EPOCHS = 10000           # количество эпох
BATCH_SIZE = 512          # число лучей за шаг
LR = 1e-3
N_SAMPLES = 32             # число точек на луче
NEAR = 2.0
FAR = 6.0

# Оптимизация памяти - уменьшаем размер для визуализации
VISUALIZATION_BATCH_SIZE = 50000  # для рендеринга полных depth карт

# Частота сохранения предсказаний для GIF (каждые N эпох)
# Для 10000 эпох сохраняем каждые 100 эпох (всего 100 кадров)
SAVE_EVERY = 100            

# Выбираем сцену для обучения
SCENE_NAME = 'fern_5view'

# Создаём директорию для результатов
os.makedirs('results', exist_ok=True)
os.makedirs('results/frames', exist_ok=True)

# ----------------------------- Фиксация seed -----------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ----------------------------- Загрузка датасета -----------------------------
# Получаем путь к папке, где находится скрипт
script_dir = os.path.dirname(os.path.abspath(__file__))
tar_path = os.path.join(script_dir, 'split_allview_npy.tar')
extract_path = os.path.join(script_dir, 'dataset')

print(f"Путь к скрипту: {script_dir}")
print(f"Путь к архиву: {tar_path}")

# Проверяем существование файла
if not os.path.exists(tar_path):
    print(f"ОШИБКА: Файл {tar_path} не найден!")
    print(f"Пожалуйста, убедитесь, что файл split_allview_npy.tar находится в папке {script_dir}")
    sys.exit(1)

print("Загрузка и распаковка датасета split_allview_npy.tar...")

# Проверка целостности архива
def is_tar_valid(tar_path):
    try:
        with tarfile.open(tar_path, 'r') as tar:
            members = tar.getmembers()
            print(f"Содержимое архива (первые 5 элементов):")
            for i, member in enumerate(members[:5]):
                print(f"  {i}: {member.name}")
            return len(members) > 0
    except Exception as e:
        print(f"Ошибка при проверке архива: {e}")
        return False

if not is_tar_valid(tar_path):
    print("ОШИБКА: Архив поврежден или не является tar-файлом!")
    sys.exit(1)

# Распаковка архива
print("Распаковка архива...")
try:
    with tarfile.open(tar_path, 'r') as tar:
        tar.extractall(extract_path)
    print(f"Датасет успешно распакован в {extract_path}")
except Exception as e:
    print(f"Ошибка при распаковке: {e}")
    print("Пробуем альтернативный метод распаковки...")
    import subprocess
    os.makedirs(extract_path, exist_ok=True)
    subprocess.run(['tar', '-xf', tar_path, '-C', extract_path], check=True)
    print("Распаковка через tar командой выполнена.")

# Загрузка данных в формате LLFF с разреженными depth
def load_llff_sparse_data(data_path, scene_name):
    """Загружает данные для конкретной сцены с разреженными depth."""
    scene_path = os.path.join(data_path, 'split_allview_new', scene_name)
    
    if not os.path.exists(scene_path):
        raise Exception(f"Сцена {scene_name} не найдена в {scene_path}")
    
    print(f"\nЗагрузка сцены: {scene_name}")
    print(f"Путь к сцене: {scene_path}")
    
    # Загружаем изображения
    train_images = np.load(os.path.join(scene_path, 'train_images.npy'), allow_pickle=True)
    test_images = np.load(os.path.join(scene_path, 'test_images.npy'), allow_pickle=True)
    
    # Загружаем позы
    train_poses = np.load(os.path.join(scene_path, 'train_poses.npy'), allow_pickle=True)
    test_poses = np.load(os.path.join(scene_path, 'test_poses.npy'), allow_pickle=True)
    
    # Загружаем bounds
    bds = np.load(os.path.join(scene_path, 'bds.npy'), allow_pickle=True)
    
    # Загружаем разреженные depth
    train_depths_obj = np.load(os.path.join(scene_path, 'train_depths.npy'), allow_pickle=True)
    
    print(f"Train images shape: {train_images.shape}, type: {train_images.dtype}")
    print(f"Train depths type: object array with {len(train_depths_obj)} elements")
    print(f"Train poses shape: {train_poses.shape}, type: {train_poses.dtype}")
    print(f"Test images shape: {test_images.shape}, type: {test_images.dtype}")
    print(f"Test poses shape: {test_poses.shape}, type: {test_poses.dtype}")
    print(f"Bounds shape: {bds.shape}, type: {bds.dtype}")
    
    # Преобразуем разреженные depth в список кортежей (ray_index, depth_value)
    sparse_depth_data = []
    invalid_coords = 0
    
    for view_idx, depth_dict in enumerate(train_depths_obj):
        coords = depth_dict['coord']  # [N, 2] - координаты пикселей (y, x)
        depths = depth_dict['depth']  # [N] - значения depth
        
        # Проверяем размеры изображения
        img_h, img_w = train_images.shape[1:3]
        print(f"View {view_idx}: получено {len(coords)} точек, размер изображения {img_h}x{img_w}")
        
        # Преобразуем координаты в индексы лучей
        for i in range(len(coords)):
            y, x = int(coords[i, 0]), int(coords[i, 1])
            
            # Проверяем, что координаты в пределах изображения
            if 0 <= y < img_h and 0 <= x < img_w:
                ray_idx = y * img_w + x
                sparse_depth_data.append({
                    'view_idx': view_idx,
                    'ray_idx': ray_idx,
                    'depth': depths[i],
                    'coord': (y, x)
                })
            else:
                invalid_coords += 1
    
    print(f"Всего разреженных depth точек: {len(sparse_depth_data)}")
    if invalid_coords > 0:
        print(f"Пропущено {invalid_coords} точек с некорректными координатами")
    
    return {
        'train_images': train_images,
        'train_depths_sparse': sparse_depth_data,
        'train_poses': train_poses,
        'test_images': test_images,
        'test_poses': test_poses,
        'bds': bds
    }

# Загружаем данные
data = load_llff_sparse_data(extract_path, SCENE_NAME)

# Преобразуем в тензоры PyTorch
images_gt = torch.from_numpy(data['train_images']).float()  # [N, H, W, 3]
poses_gt = torch.from_numpy(data['train_poses']).float()    # [N, 4, 4]

NUM_VIEWS, IMG_H, IMG_W, _ = images_gt.shape
print(f"\nРазмер изображений: {IMG_H}x{IMG_W}, число камер: {NUM_VIEWS}")
print(f"Всего лучей на view: {IMG_H * IMG_W}")

# Визуализируем исходные данные с отмеченными depth точками
fig, axes = plt.subplots(2, min(3, NUM_VIEWS), figsize=(15, 10))
for i in range(min(3, NUM_VIEWS)):
    # Показываем RGB
    axes[0, i].imshow(images_gt[i].numpy())
    axes[0, i].set_title(f'View {i} RGB')
    axes[0, i].axis('off')
    
    # Показываем изображение с отмеченными точками depth
    img_with_points = images_gt[i].numpy().copy()
    
    # Отмечаем точки, где есть depth
    depth_points = [d for d in data['train_depths_sparse'] if d['view_idx'] == i]
    for dp in depth_points[:100]:  # покажем только первые 100 точек
        y, x = dp['coord']
        if 0 <= y < IMG_H and 0 <= x < IMG_W:
            # Рисуем красную точку
            img_with_points[y, x] = [1, 0, 0]
    
    axes[1, i].imshow(img_with_points)
    axes[1, i].set_title(f'View {i} - Depth points (red), total: {len(depth_points)}')
    axes[1, i].axis('off')

plt.suptitle(f'Исходные данные из датасета - {SCENE_NAME} (RGB и разреженные depth)')
plt.tight_layout()
plt.savefig('results/original_data_sparse.png', dpi=150, bbox_inches='tight')
plt.show()

# ----------------------------- Добавление шума к depth -----------------------------
GAUSSIAN_STD = 0.03
OUTLIER_FRAC = 0.1

def add_noise_to_sparse_depth(sparse_data, gaussian_std=0.03, outlier_fraction=0.1):
    """Добавляет шум к разреженным depth данным."""
    noisy_data = []
    for item in sparse_data:
        depth = item['depth']
        # Гауссов шум
        noise = np.random.normal(0, gaussian_std * depth)
        noisy_depth = depth + noise
        
        # Выбросы
        if random.random() < outlier_fraction:
            # Заменяем на случайное значение
            noisy_depth = random.uniform(1.0, 5.0)
        
        noisy_data.append({
            'view_idx': item['view_idx'],
            'ray_idx': item['ray_idx'],
            'depth': noisy_depth,
            'coord': item['coord']
        })
    return noisy_data

print("Добавление шума к разреженным depth...")
sparse_depth_noisy = add_noise_to_sparse_depth(data['train_depths_sparse'], GAUSSIAN_STD, OUTLIER_FRAC)

# ----------------------------- Определение loss-функций -----------------------------
def l1_loss(pred, target):
    return torch.abs(pred - target).mean()

def l2_loss(pred, target):
    return ((pred - target) ** 2).mean()

huber_loss = nn.HuberLoss(delta=1.0)

# ----------------------------- Positional Encoding и NeRF -----------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, num_freqs=6):
        super().__init__()
        self.num_freqs = num_freqs
        self.freq_bands = 2.**torch.linspace(0., num_freqs-1, steps=num_freqs)

    def forward(self, x):
        encoding = [x]
        for freq in self.freq_bands:
            encoding.append(torch.sin(freq * x))
            encoding.append(torch.cos(freq * x))
        return torch.cat(encoding, dim=-1)

class SimpleNeRF(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.pos_enc = PositionalEncoding(num_freqs=6)
        enc_dim = 3 + 2*6*3  # 3 + 2*6*3 = 39
        self.net = nn.Sequential(
            nn.Linear(enc_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4)  # 3 for RGB, 1 for density
        )

    def forward(self, xyz):
        enc = self.pos_enc(xyz)
        out = self.net(enc)
        rgb = torch.sigmoid(out[..., :3])
        density = torch.relu(out[..., 3:4])
        return rgb, density

# ----------------------------- Функция рендеринга лучей (оптимизированная по памяти) -----------------------------
def render_rays_batched(model, rays_o, rays_d, near=NEAR, far=FAR, n_samples=N_SAMPLES, batch_size=VISUALIZATION_BATCH_SIZE):
    """
    Рендерит лучи батчами для экономии памяти.
    Возвращает rgb_map и depth_map для всех лучей.
    """
    num_rays = rays_o.shape[0]
    rgb_maps = []
    depth_maps = []
    
    for i in range(0, num_rays, batch_size):
        end = min(i + batch_size, num_rays)
        batch_o = rays_o[i:end]
        batch_d = rays_d[i:end]
        
        t_vals = torch.linspace(near, far, n_samples, device=rays_o.device)
        pts = batch_o[:, None, :] + t_vals[None, :, None] * batch_d[:, None, :]

        rgb, density = model(pts.reshape(-1, 3))
        rgb = rgb.reshape(-1, n_samples, 3)
        density = density.reshape(-1, n_samples, 1)

        delta = t_vals[1:] - t_vals[:-1]
        delta = torch.cat([delta, delta[-1:]])
        alpha = 1 - torch.exp(-density.squeeze(-1) * delta[None, :])
        transmittance = torch.cumprod(1 - alpha + 1e-10, dim=1)
        transmittance = torch.cat([torch.ones_like(transmittance[:, :1]), transmittance[:, :-1]], dim=1)
        weights = alpha * transmittance

        rgb_map = torch.sum(weights[..., None] * rgb, dim=1)
        depth_map = torch.sum(weights * t_vals[None, :], dim=1)
        
        rgb_maps.append(rgb_map)
        depth_maps.append(depth_map)
        
        # Очищаем память
        del rgb, density, pts, alpha, transmittance, weights
        if i % (batch_size * 10) == 0:
            torch.cuda.empty_cache()
    
    return torch.cat(rgb_maps, dim=0), torch.cat(depth_maps, dim=0)

# Функция для рендеринга небольшого батча (используется в обучении)
def render_rays_batch(model, rays_o, rays_d, near=NEAR, far=FAR, n_samples=N_SAMPLES):
    """Рендерит один батч лучей (без лишних аллокаций)."""
    t_vals = torch.linspace(near, far, n_samples, device=rays_o.device)
    pts = rays_o[:, None, :] + t_vals[None, :, None] * rays_d[:, None, :]

    rgb, density = model(pts.reshape(-1, 3))
    rgb = rgb.reshape(-1, n_samples, 3)
    density = density.reshape(-1, n_samples, 1)

    delta = t_vals[1:] - t_vals[:-1]
    delta = torch.cat([delta, delta[-1:]])
    alpha = 1 - torch.exp(-density.squeeze(-1) * delta[None, :])
    transmittance = torch.cumprod(1 - alpha + 1e-10, dim=1)
    transmittance = torch.cat([torch.ones_like(transmittance[:, :1]), transmittance[:, :-1]], dim=1)
    weights = alpha * transmittance

    rgb_map = torch.sum(weights[..., None] * rgb, dim=1)
    depth_map = torch.sum(weights * t_vals[None, :], dim=1)
    return rgb_map, depth_map

# ----------------------------- Подготовка лучей для обучения -----------------------------
def prepare_rays_for_view(view_idx):
    """Генерирует все лучи для заданного view."""
    pose = poses_gt[view_idx]  # [4, 4]
    cam_pos = pose[:3, 3]

    rays_o_list = []
    rays_d_list = []

    # Генерация лучей для всех пикселей
    for y in range(IMG_H):
        for x in range(IMG_W):
            # Направление луча через пиксель
            ray_dir = torch.tensor([(x - IMG_W/2) / IMG_W, (y - IMG_H/2) / IMG_H, -1.0], dtype=torch.float32)
            ray_dir = ray_dir / torch.norm(ray_dir)
            ray_dir = (pose[:3, :3] @ ray_dir)

            rays_o_list.append(cam_pos)
            rays_d_list.append(ray_dir)

    rays_o = torch.stack(rays_o_list)
    rays_d = torch.stack(rays_d_list)

    return rays_o, rays_d

# ----------------------------- Обучение модели с разреженными depth -----------------------------
def train_nerf_sparse(loss_fn, loss_name, view_idx=0, num_epochs=NUM_EPOCHS, lr=LR, batch_size=BATCH_SIZE):
    model = SimpleNeRF().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    depth_predictions = []
    rgb_predictions = []  # Сохраняем также RGB предсказания

    # Получаем все лучи для выбранного view
    rays_o, rays_d = prepare_rays_for_view(view_idx)
    rays_o = rays_o.to(DEVICE)
    rays_d = rays_d.to(DEVICE)

    # Получаем разреженные depth для этого view
    sparse_data = [d for d in sparse_depth_noisy if d['view_idx'] == view_idx]
    print(f"View {view_idx}: обучаем на {len(sparse_data)} разреженных depth точках")

    # Проверяем, что индексы в пределах допустимого диапазона
    max_ray_idx = IMG_H * IMG_W
    valid_indices = []
    valid_depths = []
    
    for item in sparse_data:
        if 0 <= item['ray_idx'] < max_ray_idx:
            valid_indices.append(item['ray_idx'])
            valid_depths.append(item['depth'])
    
    print(f"  Из них валидных: {len(valid_indices)}")
    
    if len(valid_indices) == 0:
        raise Exception(f"Нет валидных depth точек для view {view_idx}!")

    # Создаем маппинг индексов лучей
    ray_indices = torch.tensor(valid_indices, device=DEVICE, dtype=torch.long)
    depth_targets = torch.tensor(valid_depths, device=DEVICE, dtype=torch.float32)

    num_rays_total = len(ray_indices)
    indices = list(range(num_rays_total))

    for epoch in tqdm(range(num_epochs), desc=f"Training {loss_name}"):
        random.shuffle(indices)
        epoch_loss = 0.0
        num_batches = 0

        for start in range(0, num_rays_total, batch_size):
            end = min(start + batch_size, num_rays_total)
            batch_indices = indices[start:end]
            
            # Берем соответствующие лучи
            batch_ray_idxs = ray_indices[batch_indices]
            batch_o = rays_o[batch_ray_idxs]
            batch_d = rays_d[batch_ray_idxs]
            batch_depth_target = depth_targets[batch_indices]

            rgb_pred, depth_pred = render_rays_batch(model, batch_o, batch_d)
            loss = loss_fn(depth_pred, batch_depth_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        loss_history.append(epoch_loss / num_batches)

        # Сохраняем предсказания для визуализации (используем батчированную версию)
        if epoch % SAVE_EVERY == 0 or epoch == num_epochs-1:
            with torch.no_grad():
                full_rgb_pred, full_depth_pred = render_rays_batched(model, rays_o, rays_d)
                depth_predictions.append(full_depth_pred.cpu())
                rgb_predictions.append(full_rgb_pred.cpu())
            
            # Очищаем память после визуализации
            torch.cuda.empty_cache()
            gc.collect()

    return model, loss_history, depth_predictions, rgb_predictions, rays_o, rays_d, depth_targets, ray_indices

# ----------------------------- Обучение трёх моделей -----------------------------
print("\n" + "="*50)
print("НАЧАЛО ОБУЧЕНИЯ")
print("="*50)
print(f"Сцена: {SCENE_NAME}")
print(f"Количество эпох: {NUM_EPOCHS}")
print(f"Сохраняем предсказания каждые {SAVE_EVERY} эпох")
print(f"Всего будет создано {NUM_EPOCHS // SAVE_EVERY + 1} кадров для GIF")

# Автоматически выбираем view с наибольшим количеством точек
view_depth_counts = {}
for v in range(NUM_VIEWS):
    count = len([d for d in sparse_depth_noisy if d['view_idx'] == v])
    view_depth_counts[v] = count
    print(f"View {v}: {count} depth точек")

view_idx = max(view_depth_counts, key=view_depth_counts.get)
print(f"\nОбучение на view {view_idx} с {view_depth_counts[view_idx]} разреженными depth точками...")

print("\nОбучение с L1 loss...")
model_l1, hist_l1, depth_preds_l1, rgb_preds_l1, rays_o, rays_d, depth_targets, ray_indices = train_nerf_sparse(l1_loss, "L1", view_idx=view_idx)

print("\nОбучение с L2 loss...")
model_l2, hist_l2, depth_preds_l2, rgb_preds_l2, _, _, _, _ = train_nerf_sparse(l2_loss, "L2", view_idx=view_idx)

print("\nОбучение с Huber loss (delta=1.0)...")
model_huber, hist_huber, depth_preds_huber, rgb_preds_huber, _, _, _, _ = train_nerf_sparse(huber_loss, "Huber", view_idx=view_idx)

# ----------------------------- Оценка на разреженных depth -----------------------------
print("\n" + "="*50)
print("ОЦЕНКА МОДЕЛЕЙ")
print("="*50)

with torch.no_grad():
    # Получаем предсказания только для лучей с depth (используем батчированную версию)
    _, depth_pred_all = render_rays_batched(model_l1, rays_o, rays_d)
    depth_pred_l1_sparse = depth_pred_all[ray_indices]
    
    _, depth_pred_all = render_rays_batched(model_l2, rays_o, rays_d)
    depth_pred_l2_sparse = depth_pred_all[ray_indices]
    
    _, depth_pred_all = render_rays_batched(model_huber, rays_o, rays_d)
    depth_pred_huber_sparse = depth_pred_all[ray_indices]

def compute_metrics(pred, gt):
    abs_rel = torch.abs(pred - gt).mean() / gt.mean()
    sq_rel = ((pred - gt)**2).mean() / gt.mean()
    rmse = torch.sqrt(((pred - gt)**2).mean())
    delta1 = (torch.abs(pred - gt) / gt < 0.01).float().mean() * 100
    return abs_rel.item(), sq_rel.item(), rmse.item(), delta1.item()

metrics_l1 = compute_metrics(depth_pred_l1_sparse, depth_targets)
metrics_l2 = compute_metrics(depth_pred_l2_sparse, depth_targets)
metrics_huber = compute_metrics(depth_pred_huber_sparse, depth_targets)

print("\n--- Метрики на разреженных depth ---")
print(f"{'Loss':<10} {'AbsRel':<10} {'SqRel':<10} {'RMSE':<10} {'δ<1%':<10}")
print("-" * 50)
print(f"{'L1':<10} {metrics_l1[0]:<10.4f} {metrics_l1[1]:<10.4f} {metrics_l1[2]:<10.4f} {metrics_l1[3]:<10.2f}")
print(f"{'L2':<10} {metrics_l2[0]:<10.4f} {metrics_l2[1]:<10.4f} {metrics_l2[2]:<10.4f} {metrics_l2[3]:<10.2f}")
print(f"{'Huber':<10} {metrics_huber[0]:<10.4f} {metrics_huber[1]:<10.4f} {metrics_huber[2]:<10.4f} {metrics_huber[3]:<10.2f}")

# ----------------------------- Визуализация результатов -----------------------------
# Кривые обучения
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(hist_l1, label='L1', linewidth=2, color='red')
plt.plot(hist_l2, label='L2', linewidth=2, color='blue')
plt.plot(hist_huber, label='Huber', linewidth=2, color='green')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title(f'Training loss curves (sparse depth) - {NUM_EPOCHS} epochs')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
# Показываем предсказания для первых 100 разреженных точек
x_axis = range(min(100, len(depth_targets)))
plt.plot(x_axis, depth_targets[:100].cpu(), label='Clean GT (noisy)', linewidth=2, color='black')
plt.plot(x_axis, depth_pred_l1_sparse[:100].cpu(), '--', label='L1 pred', alpha=0.7, color='red')
plt.plot(x_axis, depth_pred_l2_sparse[:100].cpu(), '--', label='L2 pred', alpha=0.7, color='blue')
plt.plot(x_axis, depth_pred_huber_sparse[:100].cpu(), '--', label='Huber pred', alpha=0.7, color='green')
plt.xlabel('Sparse point index')
plt.ylabel('Depth')
plt.legend()
plt.title('Depth prediction comparison (first 100 sparse points)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/training_curves_sparse.png', dpi=150, bbox_inches='tight')
plt.show()

# Визуализация depth карт (полных) - используем батчированную версию
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

print("Рендеринг полных depth карт для визуализации...")

with torch.no_grad():
    _, depth_full_l1 = render_rays_batched(model_l1, rays_o, rays_d)
    _, depth_full_l2 = render_rays_batched(model_l2, rays_o, rays_d)
    _, depth_full_huber = render_rays_batched(model_huber, rays_o, rays_d)

depth_full_l1_np = depth_full_l1.cpu().reshape(IMG_H, IMG_W).numpy()
depth_full_l2_np = depth_full_l2.cpu().reshape(IMG_H, IMG_W).numpy()
depth_full_huber_np = depth_full_huber.cpu().reshape(IMG_H, IMG_W).numpy()

# Очищаем память после рендеринга
torch.cuda.empty_cache()
gc.collect()

# Создаем маску для отображения разреженных точек
sparse_mask = np.zeros((IMG_H, IMG_W))
for dp in sparse_depth_noisy:
    if dp['view_idx'] == view_idx and 0 <= dp['coord'][0] < IMG_H and 0 <= dp['coord'][1] < IMG_W:
        y, x = dp['coord']
        sparse_mask[y, x] = dp['depth']

axes[0, 0].imshow(images_gt[view_idx].numpy())
axes[0, 0].set_title('RGB')
axes[0, 0].axis('off')

axes[0, 1].imshow(sparse_mask, cmap='viridis', vmin=NEAR, vmax=FAR)
axes[0, 1].set_title(f'Sparse GT (points: {len([d for d in sparse_depth_noisy if d["view_idx"] == view_idx])})')
axes[0, 1].axis('off')

axes[0, 2].imshow(depth_full_l1_np, cmap='viridis', vmin=NEAR, vmax=FAR)
axes[0, 2].set_title('L1 Full Depth')
axes[0, 2].axis('off')

axes[0, 3].imshow(depth_full_huber_np, cmap='viridis', vmin=NEAR, vmax=FAR)
axes[0, 3].set_title('Huber Full Depth')
axes[0, 3].axis('off')

# Ошибки
error_l1 = np.abs(depth_full_l1_np - sparse_mask)
error_l2 = np.abs(depth_full_l2_np - sparse_mask)
error_huber = np.abs(depth_full_huber_np - sparse_mask)

# Маскируем области без данных
error_l1[sparse_mask == 0] = np.nan
error_l2[sparse_mask == 0] = np.nan
error_huber[sparse_mask == 0] = np.nan

axes[1, 0].imshow(np.zeros_like(error_l1), cmap='hot', vmin=0, vmax=0.5)
axes[1, 0].set_title('No error (reference)')
axes[1, 0].axis('off')

axes[1, 1].imshow(np.zeros_like(error_l1), cmap='hot', vmin=0, vmax=0.5)
axes[1, 1].set_title('No error (reference)')
axes[1, 1].axis('off')

im = axes[1, 2].imshow(error_l1, cmap='hot', vmin=0, vmax=0.5)
axes[1, 2].set_title(f'L1 Error (mean at points: {np.nanmean(error_l1):.3f})')
axes[1, 2].axis('off')
plt.colorbar(im, ax=axes[1, 2], fraction=0.046)

im = axes[1, 3].imshow(error_huber, cmap='hot', vmin=0, vmax=0.5)
axes[1, 3].set_title(f'Huber Error (mean at points: {np.nanmean(error_huber):.3f})')
axes[1, 3].axis('off')
plt.colorbar(im, ax=axes[1, 3], fraction=0.046)

plt.suptitle(f'Результаты на view {view_idx} - {SCENE_NAME} ({NUM_EPOCHS} epochs)', fontsize=14)
plt.tight_layout()
plt.savefig('results/depth_results_sparse.png', dpi=150, bbox_inches='tight')
plt.show()

# ----------------------------- Создание GIF-анимации -----------------------------
print("\n" + "="*50)
print("СОЗДАНИЕ GIF-АНИМАЦИИ")
print("="*50)

def create_training_gif_sparse(depth_predictions, rgb_predictions, loss_name, depth_targets, ray_indices, img_h, img_w, images_gt, view_idx):
    frames = []
    frame_dir = f'results/frames/{loss_name}_sparse'
    os.makedirs(frame_dir, exist_ok=True)

    # Создаем базовое изображение с разреженными точками
    sparse_img = np.zeros((img_h, img_w))
    valid_depths = []
    for idx, depth_val in enumerate(depth_targets.cpu().numpy()):
        ray_idx = ray_indices[idx].item()
        if 0 <= ray_idx < img_h * img_w:
            y = ray_idx // img_w
            x = ray_idx % img_w
            if 0 <= y < img_h and 0 <= x < img_w:
                sparse_img[y, x] = depth_val
                valid_depths.append(depth_val)
    
    # Определяем единый диапазон для визуализации depth на основе ВСЕХ данных
    all_depths = []
    
    # Добавляем разреженные GT
    all_depths.extend(valid_depths)
    
    # Добавляем предсказания depth
    for depth_pred in depth_predictions:
        depth_pred_np = depth_pred.reshape(img_h, img_w).numpy()
        valid_pred = depth_pred_np[depth_pred_np > 0]
        all_depths.extend(valid_pred.tolist())
    
    if all_depths:
        vmin_global = np.percentile(all_depths, 2)  # 2-й перцентиль
        vmax_global = np.percentile(all_depths, 98)  # 98-й перцентиль
        print(f"  {loss_name}: глобальный диапазон визуализации depth [{vmin_global:.3f}, {vmax_global:.3f}]")
    else:
        vmin_global, vmax_global = NEAR, FAR
        print(f"  {loss_name}: используем стандартный диапазон [{NEAR}, {FAR}]")

    # Исходное RGB изображение
    original_rgb = images_gt[view_idx].numpy()

    for i, (depth_pred, rgb_pred) in enumerate(zip(depth_predictions, rgb_predictions)):
        epoch_num = i * SAVE_EVERY
        # ИЗМЕНЕНО: размер фигуры уменьшен вдвое (было 18,5)
        fig, axes = plt.subplots(1, 3, figsize=(9, 2.5))
        
        depth_pred_np = depth_pred.reshape(img_h, img_w).numpy()
        rgb_pred_np = rgb_pred.reshape(img_h, img_w, 3).numpy()
        
        # Левое: исходное RGB
        axes[0].imshow(original_rgb)
        axes[0].set_title(f'Original RGB (View {view_idx})')
        axes[0].axis('off')
        
        # Среднее: разреженный GT с маскировкой нулей
        masked_sparse = sparse_img.copy()
        masked_sparse[masked_sparse == 0] = np.nan
        
        im1 = axes[1].imshow(masked_sparse, cmap='viridis', vmin=vmin_global, vmax=vmax_global)
        axes[1].set_facecolor('lightgray')
        axes[1].set_title(f'Sparse Depth GT (epoch {epoch_num})')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046)

        # Правое: предсказанная RGB-карта (ИСПРАВЛЕНО)
        axes[2].imshow(rgb_pred_np)
        axes[2].set_title(f'{loss_name} - Predicted RGB')
        axes[2].axis('off')

        plt.suptitle(f'Training Progress - {loss_name} Loss (Epoch {epoch_num})', fontsize=14)
        plt.tight_layout()

        frame_path = f'{frame_dir}/epoch_{epoch_num:03d}.png'
        plt.savefig(frame_path, dpi=100, bbox_inches='tight')
        plt.close()
        frames.append(imageio.imread(frame_path))
        
        # Очищаем память после каждого кадра
        torch.cuda.empty_cache()
        gc.collect()

    gif_path = f'results/training_progress_{loss_name}_sparse.gif'
    imageio.mimsave(gif_path, frames, duration=0.5)
    print(f"GIF сохранён: {gif_path}")
    return gif_path

# Создаем GIF для каждой модели
gif_l1 = create_training_gif_sparse(depth_preds_l1, rgb_preds_l1, "L1", depth_targets, ray_indices, IMG_H, IMG_W, images_gt, view_idx)
gif_l2 = create_training_gif_sparse(depth_preds_l2, rgb_preds_l2, "L2", depth_targets, ray_indices, IMG_H, IMG_W, images_gt, view_idx)
gif_huber = create_training_gif_sparse(depth_preds_huber, rgb_preds_huber, "Huber", depth_targets, ray_indices, IMG_H, IMG_W, images_gt, view_idx)

# ----------------------------- Финальный отчёт -----------------------------
print("\n" + "="*50)
print("ФИНАЛЬНЫЙ ОТЧЁТ")
print("="*50)
print(f"Сцена: {SCENE_NAME}, View: {view_idx}")
print(f"Количество эпох: {NUM_EPOCHS}")
print(f"Тип данных: разреженные depth ({len(sparse_depth_noisy)} точек всего, {len([d for d in sparse_depth_noisy if d['view_idx'] == view_idx])} для view {view_idx})")

# Сохраняем результаты в текстовый файл
with open(f'results/experiment_results_sparse_{NUM_EPOCHS}epochs.txt', 'w') as f:
    f.write("="*60 + "\n")
    f.write("СРАВНЕНИЕ LOSS-ФУНКЦИЙ ДЛЯ DEPTH SUPERVISION В NeRF\n")
    f.write("="*60 + "\n\n")
    f.write(f"СЦЕНА: {SCENE_NAME}, VIEW: {view_idx}\n")
    f.write(f"КОЛИЧЕСТВО ЭПОХ: {NUM_EPOCHS}\n")
    f.write(f"ТИП ДАННЫХ: разреженные depth\n")
    f.write(f"  Всего точек: {len(sparse_depth_noisy)}\n")
    f.write(f"  Точек для view {view_idx}: {len([d for d in sparse_depth_noisy if d['view_idx'] == view_idx])}\n\n")
    f.write("ПАРАМЕТРЫ ЭКСПЕРИМЕНТА:\n")
    f.write(f"  Гауссов шум (σ): {GAUSSIAN_STD}\n")
    f.write(f"  Доля выбросов: {OUTLIER_FRAC*100}%\n")
    f.write(f"  Число эпох: {NUM_EPOCHS}\n")
    f.write(f"  Размер изображения: {IMG_H}x{IMG_W}\n")
    f.write(f"  Устройство: {DEVICE}\n\n")
    f.write("МЕТРИКИ НА РАЗРЕЖЕННЫХ DEPTH:\n")
    f.write("-" * 50 + "\n")
    f.write(f"{'Loss':<10} {'AbsRel':<12} {'SqRel':<12} {'RMSE':<12} {'δ<1%':<12}\n")
    f.write("-" * 50 + "\n")
    f.write(f"{'L1':<10} {metrics_l1[0]:<12.6f} {metrics_l1[1]:<12.6f} {metrics_l1[2]:<12.6f} {metrics_l1[3]:<12.2f}\n")
    f.write(f"{'L2':<10} {metrics_l2[0]:<12.6f} {metrics_l2[1]:<12.6f} {metrics_l2[2]:<12.6f} {metrics_l2[3]:<12.2f}\n")
    f.write(f"{'Huber':<10} {metrics_huber[0]:<12.6f} {metrics_huber[1]:<12.6f} {metrics_huber[2]:<12.6f} {metrics_huber[3]:<12.2f}\n\n")

print("\n" + "="*50)
print("ЭКСПЕРИМЕНТ УСПЕШНО ЗАВЕРШЁН!")
print("="*50)
print(f"Обучение выполнено за {NUM_EPOCHS} эпох")
print(f"Всего создано кадров для GIF: {len(depth_preds_l1)}")
print("\nВсе результаты сохранены в директории 'results'")
print("Файлы с суффиксом '_sparse' содержат результаты для разреженных depth")
print(f"Файл 'experiment_results_sparse_{NUM_EPOCHS}epochs.txt' содержит подробный отчёт")