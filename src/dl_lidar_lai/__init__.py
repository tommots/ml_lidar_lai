"""Old module name of ml_lidar_lai, kept for the Random Forest model files of the published data.

Their pickles refer to dl_lidar_lai.models.baselines. Importing that name returns the ml_lidar_lai module itself, so the
loaded objects are instances of the ml_lidar_lai classes.
"""
import importlib
import sys

models = importlib.import_module("ml_lidar_lai.models")
sys.modules[f"{__name__}.models"] = models
sys.modules[f"{__name__}.models.baselines"] = importlib.import_module("ml_lidar_lai.models.baselines")
