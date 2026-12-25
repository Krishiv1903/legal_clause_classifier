from pipeline import ClauseClassificationPipeline
from logger import logger

def main():
    logger.info("Application starting", extra={"event": "application_start"})
    pipeline = ClauseClassificationPipeline()
    pipeline.run()
    logger.info("Application finished", extra={"event": "application_complete"})

if __name__ == "__main__":
    main()
