"""Read a few masked Axis workbook records without a network or workbook mutation.

This deliberately narrow OpenXML reader supports the supplied allocation workbook.
It reads only cached cell values, never evaluates formulas or follows external links.
"""

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
from zipfile import ZipFile

from voice_agent.personas.evidence import LocalEvidenceStore
from voice_agent.personas.models import AccountEvidence

_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _decimal(value: str) -> Optional[Decimal]:
    try:
        number = Decimal(value.replace(",", ""))
        return number if number.is_finite() and number >= 0 else None
    except InvalidOperation:
        return None


def _date(value: str, epoch: datetime) -> Optional[str]:
    if not value:
        return None
    number = _decimal(value)
    if number is not None and 1 <= number <= 100000:
        return (epoch + timedelta(days=float(number))).date().isoformat()
    # Retain a bounded historical date label, not an inferred new commitment.
    return value[:40]


def _rows(
    archive: ZipFile, target: str, strings: List[str], limit: int
) -> Iterator[Tuple[int, Dict[str, str]]]:
    with archive.open(target) as stream:
        count = 0
        for _, row in ET.iterparse(stream, events=("end",)):
            if row.tag != "{" + _NS["s"] + "}row":
                continue
            values: Dict[str, str] = {}
            for cell in row.findall("s:c", _NS):
                raw = cell.find("s:v", _NS)
                value = raw.text or "" if raw is not None else ""
                if cell.get("t") == "s" and value:
                    value = strings[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall("s:is//s:t", _NS))
                values[re.sub(r"\d", "", cell.get("r", ""))] = value
            yield int(row.get("r", "0")), values
            row.clear()
            count += 1
            if count >= limit:
                break


def load_axis_samples(path: Path, rows_per_sheet: int = 3) -> LocalEvidenceStore:
    """Read the first requested data rows from Cards and AL & PL into masked evidence.

    Account IDs identify worksheet rows rather than expose original bank IDs.
    Historical payments never set payment_status=verified. Missing DPD or numeric
    facts remain unknown. Names, addresses, phones, and full account/card IDs are
    not retained in the returned records.
    """
    if not 1 <= rows_per_sheet <= 10:
        raise ValueError("Choose between one and ten sample rows per sheet")
    records: Dict[str, AccountEvidence] = {}
    with ZipFile(path) as archive:
        if sum(info.file_size for info in archive.infolist()) > 128 * 1024 * 1024:
            raise ValueError("Workbook exceeds the demo import size limit")
        strings: List[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = [
                "".join(t.text or "" for t in si.findall(".//s:t", _NS))
                for si in ET.fromstring(archive.read("xl/sharedStrings.xml"))
            ]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        properties = workbook.find("s:workbookPr", _NS)
        epoch = (
            datetime(1904, 1, 1)
            if properties is not None and properties.get("date1904") == "1"
            else datetime(1899, 12, 30)
        )
        relationships = {
            item.get("Id"): item.get("Target", "")
            for item in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        }
        for sheet in workbook.findall("s:sheets/s:sheet", _NS):
            name = sheet.get("name", "")
            if name not in ("Cards", "AL & PL"):
                continue
            target = relationships[sheet.get(_RID)]
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            rows = iter(_rows(archive, target, strings, rows_per_sheet + 1))
            _, header = next(rows)
            expected = (
                ("Account No", "DPD", "TOTAL_OUTS")
                if name == "Cards"
                else ("ACCNO", "HOST_DPD", "TOS")
            )
            if not all(column in header.values() for column in expected):
                raise ValueError("Unexpected columns in worksheet " + name)
            for number, cells in rows:
                # Duplicate source header names are intentionally not used for joins.
                data = {label: cells.get(column, "") for column, label in header.items()}
                card = name == "Cards"
                identity = cells.get("A" if card else "C", "")
                suffix = re.search(r"(\d{4})$", identity.strip())
                last_four = suffix.group(1) if suffix else None
                account_id = ("axis-cards-row-" if card else "axis-loans-row-") + str(number)
                dpd = _decimal(data.get("DPD" if card else "HOST_DPD", ""))
                records[account_id] = AccountEvidence(
                    account_id=account_id,
                    bank_name="Axis Bank",
                    last_four=last_four,
                    dpd=int(dpd) if dpd is not None and dpd == int(dpd) else None,
                    outstanding_amount=_decimal(data.get("TOTAL_OUTS" if card else "TOS", "")),
                    principal_amount=_decimal(data.get("PRINCIPAL_OUTSTD" if card else "POS", "")),
                    historical_payment_amount=_decimal(
                        data.get("LAST_PAYMENT" if card else "LAST_PAYMENT_AMOUNT", "")
                    ),
                    historical_payment_date=_date(
                        data.get("LAST_PAY_DATE" if card else "LAST_PAYMENT_DATE", ""), epoch
                    ),
                    source="Local allocation snapshot: "
                    + path.name
                    + ", "
                    + name
                    + " row "
                    + str(number),
                )
    if not records:
        raise ValueError("No supported Axis sample rows found")
    return LocalEvidenceStore(records)
