import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.visualizer import app  # noqa: E402

ALTO = """<?xml version='1.0' encoding='utf-8'?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v3#">
  <Description>
    <sourceImageInformation>
      <fileName>page.jpg</fileName>
    </sourceImageInformation>
  </Description>
  <Layout>
    <Page WIDTH="1000" HEIGHT="1500">
      <PrintSpace>
        <TextBlock HPOS="10" VPOS="20" WIDTH="300" HEIGHT="100">
          <TextLine>
            <String CONTENT="Hola" HPOS="10" VPOS="20" WIDTH="40" HEIGHT="15" />
            <SP />
            <String CONTENT="mundo" TAGREFS="paragraph-fallback"
                    HPOS="10" VPOS="20" WIDTH="300" HEIGHT="100" />
          </TextLine>
        </TextBlock>
        <ComposedBlock HPOS="400" VPOS="200" WIDTH="200" HEIGHT="80">
          <TextBlock HPOS="400" VPOS="200" WIDTH="200" HEIGHT="80">
            <TextLine>
              <String CONTENT="tabla" HPOS="400" VPOS="200" WIDTH="50" HEIGHT="15" />
            </TextLine>
          </TextBlock>
        </ComposedBlock>
        <Illustration HPOS="0" VPOS="0" WIDTH="100" HEIGHT="100" />
      </PrintSpace>
    </Page>
  </Layout>
</alto>
"""


def write_page(tmp_path, relative="book/page.jpg.xml"):
    path = tmp_path / "alto" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ALTO)
    image = tmp_path / "images" / relative.removesuffix(".xml")
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"image")
    return path


def test_parse_alto_keeps_paragraphs_words_and_table_once(tmp_path):
    path = write_page(tmp_path)
    data = app.parse_alto(path)
    assert data["width"] == 1000
    assert data["height"] == 1500
    assert data["source_image"] == "page.jpg"
    assert data["blocks"] == [
        {
            "box": [10.0, 20.0, 300.0, 100.0],
            "words": [
                {
                    "text": "Hola",
                    "box": [10.0, 20.0, 40.0, 15.0],
                    "fallback": False,
                },
                {
                    "text": "mundo",
                    "box": [10.0, 20.0, 300.0, 100.0],
                    "fallback": True,
                },
            ],
        },
        {
            "box": [400.0, 200.0, 200.0, 80.0],
            "words": [
                {
                    "text": "tabla",
                    "box": [400.0, 200.0, 50.0, 15.0],
                    "fallback": False,
                }
            ],
        },
    ]


def test_visualizer_discovers_nested_pages_and_resolves_scans(tmp_path):
    write_page(tmp_path, "volumen/sub/page.jpg.xml")
    write_page(tmp_path, "alpha/page.jpg.xml")
    visualizer = app.Visualizer(tmp_path / "images", tmp_path / "alto")
    assert visualizer.page_ids == ["alpha/page.jpg.xml", "volumen/sub/page.jpg.xml"]
    page_id = "volumen/sub/page.jpg.xml"
    assert (
        visualizer.image_path(page_id)
        == (tmp_path / "images" / "volumen" / "sub" / "page.jpg").resolve()
    )
    assert len(visualizer.page(page_id)["blocks"]) == 2


def test_visualizer_rejects_source_traversal_and_missing_images(tmp_path):
    path = write_page(tmp_path)
    path.write_text(
        ALTO.replace("<fileName>page.jpg</fileName>", "<fileName>../x.jpg</fileName>")
    )
    visualizer = app.Visualizer(tmp_path / "images", tmp_path / "alto")
    try:
        visualizer.page("book/page.jpg.xml")
    except ValueError as error:
        assert "Invalid source image name" in str(error)
    else:
        raise AssertionError("expected invalid source image name")

    path.write_text(ALTO)
    (tmp_path / "images" / "book" / "page.jpg").unlink()
    try:
        visualizer.page("book/page.jpg.xml")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected missing image error")
