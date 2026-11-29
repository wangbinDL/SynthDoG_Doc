"""Normalize training and native Qwen layout schemas before cropping.

The coordinate field fixes the scale: bbox is normalized, bbox_2d is in
thousandths. No ground truth, recognized text, or coordinate-size guess is used.
"""
import argparse
import json
import math

LABEL_ALIASES = {
    '文本': 'text', '文字': 'text', '正文': 'text', '段落': 'paragraph',
    'text_block': 'text', '标题': 'title', '章节标题': 'title', '题名': 'title',
    'heading': 'title', 'section_header': 'title', 'section_title': 'title',
    '表格': 'table', '表': 'table', '表格主体': 'table',
    '公式': 'formula', '数学公式': 'formula', '行间公式': 'interline_equation',
    'equation_isolated': 'equation', '表名': 'table_caption',
    '表格标题': 'table_caption', '表标题': 'table_caption',
    '图注': 'image_caption', '图片标题': 'image_caption', '图标题': 'image_caption',
    '页眉': 'header', '页脚': 'footer', '页码': 'page_number', '脚注': 'page_footnote',
    '图片': 'image', '图像': 'image', '插图': 'image', '照片': 'image', '图表': 'chart',
    '列表': 'list', '列表项': 'list_item', '代码': 'code', '参考文献': 'ref_text',
}


def complete_objects(text):
    """Read full JSON or the complete prefix of a truncated top-level array."""
    value = (text or '').strip()
    if value.startswith('```'):
        value = value.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        decoded = None
    if isinstance(decoded, dict):
        decoded = decoded.get('blocks') or decoded.get('layout') or []
    if isinstance(decoded, list):
        return [block for block in decoded if isinstance(block, dict)]
    if not value.startswith('['):
        return []
    decoder, position, blocks = json.JSONDecoder(), 1, []
    while position < len(value):
        while position < len(value) and value[position].isspace():
            position += 1
        try:
            block, position = decoder.raw_decode(value, position)
        except ValueError:
            break
        if isinstance(block, dict):
            blocks.append(block)
        while position < len(value) and value[position].isspace():
            position += 1
        if position >= len(value) or value[position] != ',':
            break
        position += 1
    return blocks


def validate_blocks(blocks):
    """Keep block positions stable, including boxes that cropping will reject."""
    result = []
    for index, source in enumerate(blocks):
        block = dict(source)
        try:
            coords = [float(v) for v in block['bbox']]
            if (len(coords) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in coords)
                    or coords[2] <= coords[0] or coords[3] <= coords[1]):
                raise ValueError('invalid box')
            block['bbox'] = coords
        except (TypeError, ValueError, KeyError, OverflowError):
            block['bbox'] = []
        try:
            block['order'] = int(block.get('order', index))
        except (TypeError, ValueError, OverflowError):
            block['order'] = index
        result.append(block)
    return result


def parse_layout(text):
    normalized = []
    for index, source in enumerate(complete_objects(text)):
        block = dict(source)
        if 'bbox_2d' in block:
            if 'bbox' in block:
                block['bbox'] = []  # Ambiguous conventions are never guessed.
            else:
                try:
                    block['bbox'] = [float(v) / 1000 for v in block['bbox_2d']]
                except (TypeError, ValueError, OverflowError):
                    block['bbox'] = []
        label = str(block.get('type') or block.get('label') or '').strip().lower()
        if not label and isinstance(block.get('text_content'), str):
            label = 'text'
        block['type'] = LABEL_ALIASES.get(label, label)
        block.setdefault('order', index)
        normalized.append(block)
    return validate_blocks(normalized)


def main():
    import ts_build as implementation

    ap = argparse.ArgumentParser()
    ap.add_argument('operation', choices=['crops', 'assemble'])
    args, rest = ap.parse_known_args()
    implementation._parse_blocks = parse_layout
    implementation.VERSION = 'sdd-pilot-twostage-v2-native-qwen'
    if implementation.TS_RECORD_KEY != 'index':
        raise ValueError('pilot crops must use the output index as their unique key')
    return implementation.main([args.operation, *rest])


if __name__ == '__main__':
    raise SystemExit(main())
