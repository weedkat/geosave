from dotenv import load_dotenv
from lightning.pytorch.cli import LightningCLI


if __name__ == "__main__":
    load_dotenv()
    LightningCLI(
        auto_configure_optimizers=False,
        subclass_mode_model=True,
        subclass_mode_data=True,
    )
