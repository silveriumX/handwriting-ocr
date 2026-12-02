"""Export digitized documents to Markdown, standalone HTML, and optional Google Docs."""
from html import escape
import io


def render_blocks_markdown(blocks):
    paragraphs = ["## Цифровая версия документа"]
    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            prefix = "####" if block.get("level") == 4 else "###"
            paragraphs.append(f"{prefix} {block['text']}")
        elif kind == "paragraph":
            paragraphs.append(block["text"])
        elif kind == "list":
            lines = []
            for index, item in enumerate(block["items"], 1):
                value = f"~~{item['text']}~~" if item.get("crossed_out") else item["text"]
                marker = f"{index}." if block.get("ordered") else "-"
                lines.append(f"{marker} {value}")
            paragraphs.append("\n".join(lines))
        elif kind == "callout":
            paragraphs.append(f"> {block['text']}")
        elif kind == "table":
            headers = block.get("headers") or [
                f"Колонка {i}" for i in range(1, len(block["rows"][0]) + 1)
            ]
            lines = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join("---" for _ in headers) + " |",
            ]
            for row in block["rows"]:
                padded = row + [""] * max(0, len(headers) - len(row))
                lines.append("| " + " | ".join(padded[:len(headers)]) + " |")
            paragraphs.append("\n".join(lines))
    return paragraphs


def render_markdown(title, pages, tasks, uncertain, blocks=None):
    paragraphs = [f"# {title}"]
    if blocks:
        paragraphs.extend(render_blocks_markdown(blocks))
    paragraphs.append("## Построчная расшифровка")
    for number, page in enumerate(pages, 1):
        paragraphs.append(f"### Страница {number}")
        if not page["lines"]:
            paragraphs.append("Пустая страница")
        for line in page["lines"]:
            text = line["text"]
            if line["status"] == "crossed_out":
                text = f"~~{text}~~"
            note = f" · {line['notes']}" if line["notes"] else ""
            paragraphs.append(f"- **{line['label']}** · {text}{note}")
        for key, label in (("arrows", "Стрелка"), ("frames", "Рамка")):
            paragraphs.extend(f"- {label} · {value}" for value in page[key])
    if tasks:
        paragraphs.append("## Карта задач")
        for area, lines in tasks.items():
            paragraphs.append(f"### {area}")
            paragraphs.extend(f"- {line['text']} · {line['label']}" for line in lines)
    if uncertain:
        paragraphs.append("## Спорные слова")
        for item in uncertain:
            options = " / ".join(dict.fromkeys([item["reading"], *item["alternatives"]]))
            paragraphs.append(f"- Стр. {item['page']}, строка {item['line_id']} · {options}")
    return "\n\n".join(paragraphs) + "\n"


def render_blocks_html(blocks):
    parts = ["<h2>Цифровая версия документа</h2>"]
    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            tag = "h4" if block.get("level") == 4 else "h3"
            parts.append(f"<{tag}>{escape(block['text'])}</{tag}>")
        elif kind == "paragraph":
            parts.append(f"<p>{escape(block['text'])}</p>")
        elif kind == "list":
            tag = "ol" if block.get("ordered") else "ul"
            parts.append(f"<{tag}>")
            for item in block["items"]:
                value = escape(item["text"])
                if item.get("crossed_out"):
                    value = f"<s>{value}</s>"
                parts.append(f"<li>{value}</li>")
            parts.append(f"</{tag}>")
        elif kind == "callout":
            parts.append(f"<blockquote><p>{escape(block['text'])}</p></blockquote>")
        elif kind == "table":
            parts.append('<table border="1" cellpadding="6">')
            if block.get("headers"):
                parts.append(
                    "<tr>" + "".join(f"<th>{escape(cell)}</th>" for cell in block["headers"]) + "</tr>"
                )
            for row in block["rows"]:
                parts.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>")
            parts.append("</table>")
    return parts


def render_html(title, pages, tasks, uncertain, blocks=None):
    parts = [
        '<!doctype html><html lang="ru"><head><meta charset="utf-8">'
        f"<title>{escape(title)}</title>"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;"
        "max-width:840px;margin:32px auto;padding:0 20px;line-height:1.55;color:#1d2532;}"
        "h1{color:#274565;border-bottom:1px solid #e2e8f0;padding-bottom:8px;}"
        "h2{color:#274565;margin-top:28px;}"
        "blockquote{border-left:3px solid #274565;margin:12px 0;padding:4px 14px;background:#f8fafc;}"
        "table{border-collapse:collapse;margin:12px 0;width:100%;}"
        "th,td{border:1px solid #cbd5e1;padding:6px 10px;text-align:left;}"
        "th{background:#f1f5f9;}"
        "</style></head><body>",
        f"<h1>{escape(title)}</h1>",
    ]
    if blocks:
        parts.extend(render_blocks_html(blocks))
    parts.append("<h2>Построчная расшифровка</h2>")
    colors = {"Открыто": "#245685", "Сделано": "#35654a", "Уточнить": "#8b490e"}
    for index, page in enumerate(pages, 1):
        parts.append(f"<h3>Страница {index}</h3>")
        if not page["lines"]:
            parts.append("<p>Пустая страница</p>")
        for line in page["lines"]:
            status = line["label"]
            value = escape(line["text"])
            if line["status"] == "crossed_out":
                value = f"<s>{value}</s>"
            note = f"<br><i>{escape(line['notes'])}</i>" if line["notes"] else ""
            parts.append(f'<p><b style="color:{colors[status]}">{status}</b> · {value}{note}</p>')
        for values, label in ((page["arrows"], "Стрелка"), (page["frames"], "Рамка")):
            parts.extend(f"<p><b>{label}</b> · {escape(value)}</p>" for value in values)
    if tasks:
        parts.append("<h2>Карта задач</h2>")
        for area, lines in tasks.items():
            parts.append(f"<h3>{escape(area)}</h3><ul>")
            parts.extend(f'<li>{escape(line["text"])} · {line["label"]}</li>' for line in lines)
            parts.append("</ul>")
    if uncertain:
        parts.append(
            '<h2>Спорные слова</h2><table border="1" cellpadding="6">'
            "<tr><th>Место</th><th>Чтение и варианты</th></tr>"
        )
        for item in uncertain:
            readings = " / ".join(dict.fromkeys([item["reading"], *item["alternatives"]]))
            parts.append(
                f'<tr><td>Стр. {item["page"]}, строка {item["line_id"]}</td>'
                f"<td>{escape(readings)}</td></tr>"
            )
        parts.append("</table>")
    return "".join(parts) + "</body></html>"


class GoogleDocPublisher:
    """Optional Google Docs exporter using standard Google Application Default Credentials."""

    def __init__(self, share_anyone_writer=False):
        try:
            import google.auth
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise RuntimeError(
                "Для --gdoc установите зависимости: pip install -r requirements-gdoc.txt"
            ) from exc

        credentials, _ = google.auth.default(
            scopes=[
                "https://www.googleapis.com/auth/drive",
                "https://www.googleapis.com/auth/documents",
            ]
        )
        self.drive = build("drive", "v3", credentials=credentials)
        self.docs = build("docs", "v1", credentials=credentials)
        self.share_anyone_writer = share_anyone_writer

    def publish(self, title, pages, tasks, uncertain, blocks=None):
        from googleapiclient.http import MediaIoBaseUpload

        payload = render_html(title, pages, tasks, uncertain, blocks).encode("utf-8")
        media = MediaIoBaseUpload(io.BytesIO(payload), mimetype="text/html")
        file = (
            self.drive.files()
            .create(
                body={"name": title, "mimeType": "application/vnd.google-apps.document"},
                media_body=media,
                fields="id",
            )
            .execute()
        )
        doc_id = file["id"]
        request = {
            "updateDocumentStyle": {
                "documentStyle": {
                    f"margin{side}": {"magnitude": 40, "unit": "PT"}
                    for side in ("Top", "Bottom", "Left", "Right")
                },
                "fields": "marginTop,marginBottom,marginLeft,marginRight",
            }
        }
        self.docs.documents().batchUpdate(documentId=doc_id, body={"requests": [request]}).execute()
        if self.share_anyone_writer:
            self.drive.permissions().create(
                fileId=doc_id,
                body={"type": "anyone", "role": "writer", "allowFileDiscovery": False},
            ).execute()
        return f"https://docs.google.com/document/d/{doc_id}/edit"
