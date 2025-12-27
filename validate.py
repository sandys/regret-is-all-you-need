import asyncio
import os
import sys

# Ensure paths are set (redundant if env var is set, but good for safety)
sys.path.append(os.path.join(os.getcwd(), 'APP'))
sys.path.append(os.path.join(os.getcwd(), 'APP/prime_environments/environments/androidworld'))

from prime_environments.environments.androidworld.utils.emulator_manager import EmulatorPool

async def test_launch():
    print("1. Initializing Docker Pool (1 instance)...")
    pool = EmulatorPool(size=1)
    
    # This should trigger docker run
    await pool.ensure_initialized()
    print("   Pool Initialized! Docker container should be running.")
    
    print("2. Acquiring Emulator Instance...")
    instance = await pool.acquire()
    print(f"   Acquired: {instance}")
    print(f"   Console Port: {instance.console_port}")
    print(f"   gRPC Port: {instance.grpc_port}")
    
    print("3. Success! Docker orchestration works.")
    
    print("4. Cleaning up...")
    pool.cleanup()

if __name__ == "__main__":
    try:
        asyncio.run(test_launch())
    except Exception as e:
        print(f"FAILURE: {e}")
        # If failure, try to print docker logs if possible?
        import traceback
        traceback.print_exc()
