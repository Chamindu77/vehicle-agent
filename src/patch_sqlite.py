import sys
import os

try:
    __import__('pysqlite3')
    import sys
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    # pysqlite3-binary is likely not installed (e.g. on Windows)
    # We fall back to the default sqlite3. 
    # If ChromaDB complains about older sqlite3 on Windows, 
    # the user might need to manually update the sqlite3.dll in their Python installation.
    pass
