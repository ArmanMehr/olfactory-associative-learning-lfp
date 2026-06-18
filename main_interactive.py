from configs import get_configs
from interactive.app import main
from setup_logging import setup_logging

setup_logging(level=get_configs().LOG_LEVEL)

if __name__ == "__main__":
    main()
