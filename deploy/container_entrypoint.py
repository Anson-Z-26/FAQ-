"""容器首次启动生成稳定的 Linux 会话加密密钥；不打印密钥，不复制 Windows 会话。"""
import os
import sys
from pathlib import Path
from cryptography.fernet import Fernet


def prepare_session_key(runtime=Path('/app/.runtime')):
    enabled = os.getenv('CAMPUS_SESSION_PERSIST', 'true').lower() in ('true', '1', 'yes')
    if not enabled or os.getenv('CAMPUS_SESSION_KEY'):
        return
    path = runtime / 'campus-session.key'
    runtime.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        key = path.read_bytes().strip()
    else:
        key = Fernet.generate_key()
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(key)
            handle.flush()
            os.fsync(handle.fileno())
    Fernet(key)  # 损坏或空密钥必须报错，不能悄悄生成新密钥使已保存会话失效。
    os.environ['CAMPUS_SESSION_KEY'] = key.decode('ascii')


if __name__ == '__main__':
    prepare_session_key()
    if len(sys.argv) < 2:
        raise SystemExit('Missing container command')
    os.execvp(sys.argv[1], sys.argv[1:])
