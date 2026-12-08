"""Read-only retrieval of the two legacy camera material stages for inspection."""
from pathlib import Path
import getpass
import paramiko

root = Path('outputs/custombenchmark_material_inspection_63')
root.mkdir(parents=True, exist_ok=True)
client = paramiko.SSHClient()
client.load_system_host_keys()
client.set_missing_host_key_policy(paramiko.RejectPolicy())
client.connect('192.168.100.63', username='slim', password=getpass.getpass('63 SSH password: '),
               look_for_keys=False, allow_agent=False, timeout=20)
try:
    sftp = client.open_sftp()
    for name, relative in [('camera_stand.usd', 'Object/CustomBenchmark/Geometry/camera_stand/00000/object.usd'),
                           ('realsense.usd', 'Sensor/Camera/realsense.usd')]:
        sftp.get('/data2/skylar/custom-benchmark/assets/releases/custom10-v0.1.0/Assets/' + relative,
                 str(root / name))
    sftp.close()
finally:
    client.close()
print(root)
