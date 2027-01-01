import uvicorn

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Run the ASGI development server for WebRTC-enabled live detection."

    def add_arguments(self, parser):
        parser.add_argument(
            "addrport",
            nargs="?",
            default="127.0.0.1:8000",
            help="Optional host:port (default: 127.0.0.1:8000)",
        )
        parser.add_argument(
            "--noreload",
            action="store_true",
            help="Disable the Uvicorn auto-reloader.",
        )

    def handle(self, *args, **options):
        host, port = self._parse_addrport(options["addrport"])
        reload_enabled = not options["noreload"]

        self.stdout.write(
            self.style.SUCCESS(
                f"Starting ASGI server at http://{host}:{port}/ "
                "(WebRTC live detection enabled)"
            )
        )
        uvicorn.run(
            "config.asgi:application",
            host=host,
            port=port,
            reload=reload_enabled,
        )

    @staticmethod
    def _parse_addrport(addrport):
        if ":" not in addrport:
            return "127.0.0.1", int(addrport)

        host, port = addrport.rsplit(":", 1)
        if not host:
            host = "127.0.0.1"
        return host, int(port)
