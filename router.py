"""Subscription-backed CLI router using Codex CLI and Antigravity CLI (no OpenRouter)."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

CODEX = "codex"
AGY = "agy"

DEFAULT_CODEX_BIN = os.environ.get("OCR_CODEX_BIN", "codex")
DEFAULT_AGY_BIN = os.environ.get("OCR_AGY_BIN", "agy")
DEFAULT_CODEX_MODEL = os.environ.get("OCR_CODEX_MODEL", "").strip() or None
DEFAULT_AGY_MODEL = os.environ.get("OCR_AGY_MODEL", "").strip() or None
DEFAULT_TIMEOUT = int(os.environ.get("OCR_CLI_TIMEOUT", "240"))


class RouterError(RuntimeError):
    pass


def detect_backends(codex_bin=DEFAULT_CODEX_BIN, agy_bin=DEFAULT_AGY_BIN):
    return {
        CODEX: shutil.which(codex_bin),
        AGY: shutil.which(agy_bin),
    }


def extract_json(text):
    """Extract a JSON object from raw model output (tolerates markdown fences or preamble)."""
    if not isinstance(text, str) or not text.strip():
        raise RouterError("Пустой ответ от модели")
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start:end + 1])
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    raise RouterError("Модель вернула некорректный JSON")


class SubscriptionRouter:
    """Runs vision and text steps through local Codex and/or Antigravity CLI subscriptions."""

    def __init__(
        self,
        engine="auto",
        codex_bin=DEFAULT_CODEX_BIN,
        agy_bin=DEFAULT_AGY_BIN,
        codex_model=DEFAULT_CODEX_MODEL,
        agy_model=DEFAULT_AGY_MODEL,
        timeout=DEFAULT_TIMEOUT,
    ):
        self.engine = engine
        self.codex_model = codex_model
        self.agy_model = agy_model
        self.timeout = timeout
        found = detect_backends(codex_bin, agy_bin)
        self.bins = {name: path for name, path in found.items() if path}
        if engine == "auto":
            if not self.bins:
                raise RouterError(
                    "Не найдены ни `codex`, ни `agy` в PATH. "
                    "Установите Codex CLI и/или Antigravity CLI и выполните вход по подписке."
                )
        elif engine not in self.bins:
            raise RouterError(f"Выбранный движок `{engine}` не найден в PATH.")
        self.calls = []

    def resolve_pair(self, preferred, fallback):
        """Return (primary, fallback) backend names given installed CLIs and --engine."""
        if self.engine in (CODEX, AGY):
            return self.engine, None
        has_pref = preferred in self.bins
        has_fb = fallback in self.bins
        if has_pref and has_fb:
            return preferred, fallback
        if has_pref:
            return preferred, None
        return fallback, None

    def complete(self, backend, system_prompt, texts, images=None):
        """Invoke either Codex CLI or Antigravity CLI with text blocks and optional PIL Images."""
        images = list(images or [])
        if backend not in self.bins:
            raise RouterError(f"Бэкенд `{backend}` недоступен")
        with tempfile.TemporaryDirectory(prefix="handwriting_ocr_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            image_paths = []
            for idx, img in enumerate(images, 1):
                file_path = tmp_path / f"img_{idx:02d}.jpg"
                img.save(file_path, "JPEG", quality=93)
                image_paths.append(file_path)
            if backend == CODEX:
                raw_text = self._run_codex(system_prompt, texts, image_paths, tmp_path)
            else:
                raw_text = self._run_agy(system_prompt, texts, image_paths, tmp_path)
        self.calls.append(backend)
        return extract_json(raw_text)

    def _run_codex(self, system_prompt, texts, image_paths, tmp_path):
        out_file = tmp_path / "codex_last.txt"
        cmd = [
            self.bins[CODEX],
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-o",
            str(out_file),
        ]
        if self.codex_model:
            cmd.extend(["-m", self.codex_model])
        for img_path in image_paths:
            cmd.extend(["-i", str(img_path)])
        cmd.append("-")

        prompt_parts = [system_prompt.strip(), ""]
        if image_paths:
            prompt_parts.append(
                f"Приложено изображений: {len(image_paths)} (в порядке: "
                + ", ".join(p.name for p in image_paths)
                + ")."
            )
        prompt_parts.extend(texts)
        prompt_parts.append("\nВерни ТОЛЬКО валидный JSON без пояснений и без Markdown-разметки.")
        full_prompt = "\n\n".join(part for part in prompt_parts if part)

        try:
            proc = subprocess.run(
                cmd,
                input=full_prompt,
                text=True,
                capture_output=True,
                timeout=self.timeout,
                cwd=str(tmp_path),
            )
        except subprocess.TimeoutExpired as exc:
            raise RouterError(f"Codex CLI превысил таймаут ({self.timeout} с)") from exc
        except OSError as exc:
            raise RouterError(f"Не удалось запустить Codex CLI: {exc}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"код {proc.returncode}"
            raise RouterError(f"Ошибка Codex CLI: {tail[:240]}")

        if out_file.exists():
            return out_file.read_text(encoding="utf-8")
        return proc.stdout

    def _run_agy(self, system_prompt, texts, image_paths, tmp_path):
        cmd = [
            self.bins[AGY],
            "--disable-slash-commands",
            "--dangerously-skip-permissions",
            "--output-format",
            "text",
        ]
        if self.agy_model:
            cmd.extend(["--model", self.agy_model])
        if image_paths:
            cmd.extend(["--add-dir", str(tmp_path)])

        prompt_parts = [system_prompt.strip()]
        if image_paths:
            file_list = "\n".join(f"- {p}" for p in image_paths)
            prompt_parts.append(
                "Сначала прочитай все следующие изображения через инструмент read_file "
                "(в указанном порядке):\n" + file_list
            )
        prompt_parts.extend(texts)
        prompt_parts.append(
            "Верни ТОЛЬКО валидный JSON без пояснений, преамбулы и Markdown-блоков."
        )
        full_prompt = "\n\n".join(part for part in prompt_parts if part)
        cmd.extend(["-p", full_prompt])

        try:
            proc = subprocess.run(
                cmd,
                text=True,
                capture_output=True,
                timeout=self.timeout,
                cwd=str(tmp_path),
            )
        except subprocess.TimeoutExpired as exc:
            raise RouterError(f"Antigravity CLI превысил таймаут ({self.timeout} с)") from exc
        except OSError as exc:
            raise RouterError(f"Не удалось запустить Antigravity CLI: {exc}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"код {proc.returncode}"
            raise RouterError(f"Ошибка Antigravity CLI: {tail[:240]}")

        return proc.stdout
