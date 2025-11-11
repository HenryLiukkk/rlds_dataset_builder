import matplotlib.pyplot as plt
import numpy as np
import h5py


def display_first_second_views(episode_path, fps=10):
    """
    显示数据集第一秒的主视图和腕部视图

    参数:
    - episode_path: HDF5文件路径
    - fps: 帧率，默认10fps
    """

    # 读取数据
    with h5py.File(episode_path, "r") as F:
        # 获取图像数据
        cam_high_images = F["/observations/images/cam_high"][()]
        cam_right_wrist_images = F["/observations/images/cam_right_wrist"][()]

        # 获取动作数据用于确定总帧数
        actions = F["/action"][()]
        num_frames = min(actions.shape[0], fps)  # 只显示第一秒的帧

        print(f"文件: {episode_path}")
        print(f"总帧数: {actions.shape[0]}")
        print(f"显示前 {num_frames} 帧 (第一秒)")
        print(f"图像形状 - 主视图: {cam_high_images.shape}, 腕部视图: {cam_right_wrist_images.shape}")

        # 创建子图
        fig, axes = plt.subplots(2, num_frames, figsize=(3 * num_frames, 6))
        if num_frames == 1:
            axes = axes.reshape(2, 1)

        # 显示每一帧
        for i in range(num_frames):
            # 主视图 (cam_high)
            img_high = cam_high_images[i]
            axes[0, i].imshow(img_high)
            axes[0, i].set_title(f'主视图 - 帧 {i}')
            axes[0, i].axis('off')

            # 腕部视图 (cam_right_wrist)
            img_wrist = cam_right_wrist_images[i]
            axes[1, i].imshow(img_wrist)
            axes[1, i].set_title(f'腕部视图 - 帧 {i}')
            axes[1, i].axis('off')

        plt.tight_layout()
        plt.show()


def display_single_frame_comparison(episode_path, frame_idx=0):
    """
    并排显示单个帧的主视图和腕部视图

    参数:
    - episode_path: HDF5文件路径
    - frame_idx: 要显示的帧索引
    """

    with h5py.File(episode_path, "r") as F:
        cam_high_images = F["/observations/images/cam_high"][()]
        cam_right_wrist_images = F["/observations/images/cam_right_wrist"][()]

        # 获取指定帧
        img_high = cam_high_images[frame_idx]
        img_wrist = cam_right_wrist_images[frame_idx]

        print(f"文件: {episode_path}")
        print(f"帧 {frame_idx}")
        print(f"主视图形状: {img_high.shape}")
        print(f"腕部视图形状: {img_wrist.shape}")

        # 创建对比图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        ax1.imshow(img_high)
        ax1.set_title('主视图 (cam_high)')
        ax1.axis('off')

        ax2.imshow(img_wrist)
        ax2.set_title('腕部视图 (cam_right_wrist)')
        ax2.axis('off')

        plt.tight_layout()
        plt.show()


# 使用示例
if __name__ == "__main__":
    # 获取训练文件列表
    import glob

    train_files = (glob.glob("/home/song/LHY/data/real/put_capybara_into_the_box/train/*.hdf5") +
                   glob.glob("/home/song/LHY/data/real/put_NAILONG_into_the_box/train/*.hdf5"))

    if train_files:
        # 显示第一个文件的第一秒
        first_file = train_files[0]
        print("=" * 50)
        print("显示第一个文件的第一秒视图")
        print("=" * 50)
        display_first_second_views(first_file)

        print("\n" + "=" * 50)
        print("显示第一个文件的第一帧对比")
        print("=" * 50)
        display_single_frame_comparison(first_file, frame_idx=0)

        # 可选：显示多个文件的第一帧
        print("\n" + "=" * 50)
        print("显示前3个文件的第一帧")
        print("=" * 50)
        for i, file_path in enumerate(train_files[:3]):
            print(f"\n文件 {i + 1}: {file_path.split('/')[-1]}")
            display_single_frame_comparison(file_path, frame_idx=0)
    else:
        print("未找到数据文件，请检查路径是否正确")