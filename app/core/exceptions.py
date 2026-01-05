"""
Custom exceptions for the ABSA API
"""

class ABSAException(Exception):
    """Base exception for ABSA API"""
    pass

class ModelLoadError(ABSAException):
    """Raised when model fails to load"""
    pass

class FileSizeError(ABSAException):
    """Raised when uploaded file exceeds size limit"""
    pass

class InvalidDataError(ABSAException):
    """Raised when input data format is invalid"""
    pass

class PredictionError(ABSAException):
    """Raised when prediction fails"""
    pass
