from __future__ import annotations

import zipfile

from cetus8.data.normalize import _bookticker


def test_bookticker_chunked_headered_zip(tmp_path):
    symbol = "TESTUSDT"
    path = tmp_path / "bookticker" / symbol
    path.mkdir(parents=True)
    rows = [
        "transaction_time,event_time,update_id,symbol,bid_price,bid_qty,ask_price,ask_qty",
        "1704067200000,1704067200000,1,TESTUSDT,99,1,101,1",
        "1704067260000,1704067260000,2,TESTUSDT,100,1,102,1",
        "1704070800000,1704070800000,3,TESTUSDT,199,1,201,1",
        "1704070860000,1704070860000,4,TESTUSDT,200,1,202,1",
    ]
    with zipfile.ZipFile(path / "TESTUSDT-bookTicker-2024-01.zip", "w") as archive:
        archive.writestr("TESTUSDT-bookTicker-2024-01.csv", "\n".join(rows))

    out = _bookticker(tmp_path, symbol)
    assert len(out) == 2
    assert out.loc[0, "book_bid_median"] == 99.5
    assert out.loc[0, "book_ask_median"] == 101.5
    assert out.loc[0, "bookticker_obs_count"] == 2
    assert out.loc[1, "book_bid_median"] == 199.5
