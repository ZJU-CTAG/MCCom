# 训练数据审核样本

从每个分片前 128 条经过基本排除的文件中构造审核子集。以下选自含新 ID 且不超过 165 个 token 的短样本，便于检查边界。展示完整序列，保留缩进和换行。逻辑语句特意展示跨物理行的例子。序列中的 EOS 参与损失计算。

## 1. 物理单行，124 个 token

分片 data-00028-of-00144，审核缓存内的零基索引 85。

~~~text
<SUFFIX>   assert out == string+'\n'

def test_puts_no_newline(capfd):
   string = 'Dogs are evil'
   puts(string, newline=False)
   out, err = capfd.readouterr()
   assert out == string<PREFIX>from clivia.text import puts

def test_puts_newline(capfd):
   string = 'Cat is cute'
   puts(string)
<MIDDLE>   out, err = capfd.readouterr()
<EOS>
~~~

实际新 ID 为 16045（' test_'）、16216（'s_'）、16067（'=False'）、16045（' test_'）、16216（'s_'）。

## 2. 物理单行，107 个 token

分片 data-00069-of-00144，审核缓存内的零基索引 5。

~~~text
<SUFFIX>

from grandchallenge.flatpages.views import (
    FlatPageCreate,
    FlatPageUpdate,
)

app_name = "flatpages"

urlpatterns = [
    path("create/", FlatPageCreate.as_view(), name="create"),
    path("<int:pk>/update/", FlatPageUpdate.as_view(), name="update"),
]
<PREFIX>from django.urls im<MIDDLE>port path
<EOS>
~~~

实际新 ID 为 16010（'_name'）、16071（' = "'）、16060（' = ['）。

## 3. 逻辑语句，162 个 token

分片 data-00034-of-00144，审核缓存内的零基索引 109。

~~~text
<SUFFIX>

def pytest_generate_tests(metafunc):
    if "inserts" in metafunc.fixturenames:
        metafunc.parametrize("inserts", [metafunc.config.getoption("inserts")])
    if "operations" in metafunc.fixturenames:
        metafunc.parametrize("operations", [metafunc.config.getoption("operations")])
<PREFIX>def pytest_addoption(parser):
    parser.addoption("--inserts", type="int", help="how many inserts", default=2000)

<MIDDLE>    parser.addoption(
        "--operations", type="int", help="how many operations", default=5000
    )
<EOS>
~~~

实际新 ID 为 16153（'test_'）、16037（'    if'）、16018（'.get'）、16037（'    if'）、16018（'.get'）、16059（'.add'）、16059（'.add'）。

## 4. 逻辑语句，91 个 token

分片 data-00027-of-00144，审核缓存内的零基索引 161。

~~~text
<SUFFIX>from .spacing import create_remove_spacing_augmenter
from .swap import create_char_swap_augmenter
<PREFIX>from .casing import create_random_casing_augmenter
from .replace import (
    create_ch<MIDDLE>ar_random_augmenter,
    create_char_replace_augmenter,
    create_keystroke_error_augmenter,
)
<EOS>
~~~

实际新 ID 为 16128（'_key'）。

## 5. 左到右，108 个 token

分片 data-00077-of-00144，审核缓存内的零基索引 26。

~~~text
class MyNumbers:
    def __init__(self):
        pass

    def get_byte(self):
        return 2 ** 7 - 1

    def get_short(self):
        return 2 ** 15 - 1

    def get_int(self):
        return 2 ** 31 - 1

    def get_long(self):
        return 2 ** 63 - 1

    def get_bigint(self):
        return 2 ** 127 - 1
<EOS>
~~~

实际新 ID 为 16064（' get_'）、16028（'(self):'）、16064（' get_'）、16028（'(self):'）、16014（'        return'）、16006（'    def'）、16064（' get_'）、16005（'(self'）、16006（'    def'）、16028（'(self):'）、16014（'        return'）、16006（'    def'）、16064（' get_'）、16005（'(self'）、16014（'        return'）。
