import sys
import traceback
try:
    import prompts
    print("Module loaded")
    print(f"Attributes: {[x for x in dir(prompts) if not x.startswith('_')]}")
except Exception as e:
    print(f"Error: {e}")
    traceback.print_exc()
