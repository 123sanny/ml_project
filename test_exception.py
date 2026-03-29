from src.exception import CustomException
import sys

try:
    a = 10
    b = 0

    print(a / b)   # ❌ error आएगा

except Exception as e:
    raise CustomException(e, sys)