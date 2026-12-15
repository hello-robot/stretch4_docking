import time

from loguru import logger
from stretch4_pyhesai_wrapper.ptc_client import HesaiPtcError


LIDAR_READY_TIMEOUT_S = 30.0
RETRY_PERIOD_S = 0.5


def call_when_ready(fn, ip, *args, timeout_s=LIDAR_READY_TIMEOUT_S):
    """Call `fn(ip, *args)` from ptc_client, retrying until the LiDAR answers.

    The command itself is retried, rather than gating on ptc_reachable(), because a booting
    LiDAR accepts TCP connections before it can answer commands. Only use this with commands
    that are safe to repeat. Raises HesaiPtcError if there's no answer within `timeout_s`.
    """
    start = time.monotonic()
    waiting = False
    while True:
        try:
            result = fn(ip, *args)
        except HesaiPtcError as e:
            if time.monotonic() - start >= timeout_s:
                raise HesaiPtcError(
                    f"LiDAR at {ip} not ready after {timeout_s:.0f}s ({e}). Is it powered and connected?"
                ) from e
            if not waiting:
                logger.warning(f"LiDAR at {ip} not ready ({e}), waiting up to {timeout_s:.0f}s...")
                waiting = True
            time.sleep(RETRY_PERIOD_S)
        else:
            if waiting:
                logger.info(f"LiDAR at {ip} ready after {time.monotonic() - start:.1f}s")
            return result
