import traceback
try:
    from chatbot import HiringAssistant
    print("Success: chatbot imported OK")
except Exception as e:
    print("Error during import:")
    traceback.print_exc()
