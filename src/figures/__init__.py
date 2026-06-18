from configs import get_configs
from setup_logging import setup_logging

setup_logging(level=get_configs().LOG_LEVEL)
