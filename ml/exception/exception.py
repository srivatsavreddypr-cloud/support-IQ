class SupportIQException(RuntimeError):
    """A stage failure; the original exception remains available as __cause__."""
    def __init__(self, stage, error):
        super().__init__(f"SupportIQ {stage} failed: {error}")
        self.stage = stage
