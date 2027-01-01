import json

from .utils import RefTestCase, RegularNamedTemporaryFile as NamedTemporaryFile
from ..gw import App, getargs


class TestStatusOnlyServer(RefTestCase):
    """A server with no clients and a statusprefix only serves status PVs (#159)."""

    def test_no_clients_with_statusprefix(self):
        conf = {
            "version": 2,
            "clients": [
                {
                    "name": "cam1",
                    "addrlist": "127.0.0.1",
                    "autoaddrlist": False,
                    "serverport": 15085,
                    "bcastport": 15086,
                }
            ],
            "servers": [
                {
                    "name": "$name",
                    "clients": [],
                    "addrlist": "",
                    "autoaddrlist": False,
                    "serverport": 15075,
                    "bcastport": 15076,
                    "statusprefix": "GW:STS:",
                }
            ],
        }
        with NamedTemporaryFile(mode='w+') as F:
            json.dump(conf, F)
            F.flush()
            app = App(getargs().parse_args([F.name]))
        self.assertIsNotNone(app)
        del app
