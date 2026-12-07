"""容器重建后复用会话密钥，避免持久卷中的登录连接失效。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from cryptography.fernet import Fernet

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deploy.container_entrypoint import prepare_session_key


class ContainerKeyTests(unittest.TestCase):
    def test_recreation_reuses_persisted_key(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{},clear=True):
            path=Path(folder)
            prepare_session_key(path)
            first=os.environ.pop('CAMPUS_SESSION_KEY')
            payload=Fernet(first.encode()).encrypt(b'test-session')
            prepare_session_key(path)
            self.assertEqual(first,os.environ['CAMPUS_SESSION_KEY'])
            self.assertEqual(Fernet(os.environ['CAMPUS_SESSION_KEY'].encode()).decrypt(payload),b'test-session')

    def test_explicit_key_and_disabled_persistence_do_not_create_files(self):
        for config in [{'CAMPUS_SESSION_KEY':Fernet.generate_key().decode()}, {'CAMPUS_SESSION_PERSIST':'false'}]:
            with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,config,clear=True):
                prepare_session_key(Path(folder))
                self.assertEqual(list(Path(folder).iterdir()),[])

    def test_invalid_existing_key_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{},clear=True):
            path=Path(folder);(path/'campus-session.key').write_bytes(b'corrupted-key')
            with self.assertRaises(ValueError):prepare_session_key(path)
            self.assertEqual((path/'campus-session.key').read_bytes(),b'corrupted-key')


if __name__=='__main__':unittest.main()
