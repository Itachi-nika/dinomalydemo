from anomalib.data import MVTecAD
from anomalib.models import Dinomaly
from anomalib.engine import Engine
import torch
import gc

def main():
    # (optional) Clear GPU memory before training
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # (optional) Just a controll check
    print("CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available(): 
        print("GPU Name:", torch.cuda.get_device_name(0))

    # Dataset
    datamodule = MVTecAD(
        root = "./data/MVTecAD",
        category = "bottle",
        train_batch_size = 1,
        eval_batch_size = 1,
        num_workers = 2
    )

    # smaller preproccesing to reduce memory usage
    pre_processor = Dinomaly.configure_pre_processor(
        image_size = (256, 256),
        crop_size = 224,
    )

    # Model
    model = Dinomaly(
        pre_processor = pre_processor
    )

    # The Engine
    engine = Engine(
        max_epochs = 5,
        precision = "16-mixed",
        default_root_dir ="./outputs"
    )



    # Training
    engine.fit(model=model, datamodule = datamodule)

    # Testing
    test_results = engine.test(model=model, datamodule=datamodule)
    print(test_results)

    if __name__ == "__main__":
        main()