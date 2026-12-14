"""
Module to train the YOLO models.
"""

from pathlib import Path

from ultralytics import YOLO

from pyro_train.carbon import start_tracker, stop_and_save
from pyro_train.model.yolo.augment import install_camera_robustness_augmentations


def load_pretrained_model(model_str: str) -> YOLO:
    """
    Loads the pretrained `model`
    """
    return YOLO(model_str)


def train(
    model: YOLO,
    data_yaml_path: Path,
    params: dict,
    device: str = "cpu",
    project: str = "data/04_models/yolo/",
    experiment_name: str = "train",
):
    """
    Main function for running a train run.
    """
    assert data_yaml_path.exists(), f"data_yaml_path does not exist, {data_yaml_path}"
    install_camera_robustness_augmentations()
    default_params = {
        # train parameters
        "batch": 16,
        "cos_lr": False,
        "epochs": 100,
        "imgsz": 640,
        "lr0": 0.01,
        "lrf": 0.01,
        "optimizer": "auto",
        "patience": 100,
        "warmup_epochs": 3,
        # eval parameters
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "iou": 0.6,
        "single_cls": True,
        # data augmentation parameters
        "close_mosaic": 10,
        "degrees": 0.0,
        "fliplr": 0.5,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "mixup": 0.0,
        "shear": 0.0,
        "translate": 0.1,
    }
    params = {**default_params, **params}

    tracker = start_tracker(experiment_name)
    status = "failed"
    try:
        model.train(
            project=str(Path(project).resolve()),
            name=experiment_name,
            data=data_yaml_path.absolute(),
            device=device,
            # train Parameters
            batch=params["batch"],
            cos_lr=params["cos_lr"],
            epochs=params["epochs"],
            imgsz=params["imgsz"],
            lr0=params["lr0"],
            lrf=params["lrf"],
            optimizer=params["optimizer"],
            patience=params["patience"],
            warmup_epochs=params["warmup_epochs"],
            # val parameters
            box=params["box"],
            cls=params["cls"],
            dfl=params["dfl"],
            iou=params["iou"],
            single_cls=params["single_cls"],
            # Data Augmentation parameters
            close_mosaic=params["close_mosaic"],
            degrees=params["degrees"],
            fliplr=params["fliplr"],
            hsv_h=params["hsv_h"],
            hsv_s=params["hsv_s"],
            hsv_v=params["hsv_v"],
            mixup=params["mixup"],
            shear=params["shear"],
            translate=params["translate"],
        )
        status = "ok"
    finally:
        trainer = getattr(model, "trainer", None)
        save_dir = (
            Path(trainer.save_dir)
            if trainer is not None
            else Path(project).resolve() / experiment_name
        )
        stop_and_save(tracker, save_dir, status)
