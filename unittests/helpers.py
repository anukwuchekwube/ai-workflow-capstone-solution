"""shared helpers: test folders are wiped before each test, production folders are only snapshotted"""
import glob
import os
import shutil

import logger
import model


def wipe_test_dirs():
    for path in (model.model_dir(test=True), logger.log_dir(test=True)):
        if os.path.isdir(path):
            shutil.rmtree(path)


def production_snapshot():
    """names and sizes of every production model/log file (not the test sub-folders)"""
    files = glob.glob(os.path.join(model.model_dir(), '*')) + glob.glob(os.path.join(logger.log_dir(), '*'))
    return sorted((f, os.path.getsize(f)) for f in files if os.path.isfile(f))
