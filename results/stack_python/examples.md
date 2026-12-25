# 续训前后的切分对照

每一对引号标记一个 token，空格保留在引号内。示例按完整答案独立编码。

## 构造示例 for i in range(

~~~text
'for i in range('
原来 5 个    'for' ' i' ' in' ' range' '('
现在 2 个    'for' ' i in range('
~~~

## 构造示例 for i in range(len(x)):

~~~text
'    for i in range(len(x)):'
原来 10 个    '   ' ' for' ' i' ' in' ' range' '(' 'len' '(' 'x' ')):'
现在 5 个    '    for' ' i in range(' 'len' '(x' ')):'
~~~

## 构造示例 def __init__(self, x):

~~~text
'    def __init__(self, x):'
原来 9 个    '   ' ' def' ' __' 'init' '__(' 'self' ',' ' x' '):'
现在 3 个    '    def __init__(self,' ' x' '):'
~~~

## 构造示例 if x is not None:

~~~text
'    if x is not None:'
原来 7 个    '   ' ' if' ' x' ' is' ' not' ' None' ':'
现在 3 个    '    if' ' x' ' is not None:'
~~~

## repo_api · huggingface_diffusers/10

~~~text
'        inputs = self.get_dummy_inputs(device)'
原来 13 个    '       ' ' inputs' ' =' ' self' '.' 'get' '_' 'dummy' '_' 'inputs' '(' 'device' ')'
现在 10 个    '       ' ' inputs' ' = self.' 'get_' 'dummy' '_' 'inputs' '(' 'device' ')'
~~~

## repo_func · CarperAI--trlx/1

~~~text
'        _DATAPIPELINE[name] = cls\n        setattr(sys.modules[__name__], name, cls)\n        return cls\n'
原来 33 个    '       ' ' _' 'D' 'AT' 'API' 'PE' 'LINE' '[' 'name' ']' ' =' ' cls' '\n' '       ' ' setattr' '(' 'sys' '.' 'modules' '[' '__' 'name' '__' '],' ' name' ',' ' cls' ')' '\n' '       ' ' return' ' cls' '\n'
现在 31 个    '       ' ' _' 'D' 'AT' 'API' 'PE' 'LINE' '[' 'name' '] =' ' cls' '\n' '       ' ' setattr' '(' 'sys' '.' 'modules' '[' '__' 'name' '__' '],' ' name' ',' ' cls' ')' '\n' '        return' ' cls' '\n'
~~~

## repo_line · huggingface_diffusers/10

~~~text
'                filename = os.path.split(path)[-1]'
原来 13 个    '               ' ' filename' ' =' ' os' '.' 'path' '.' 'split' '(' 'path' ')[-' '1' ']'
现在 9 个    '               ' ' filename' ' =' ' os.path.' 'split' '(' 'path' ')[-' '1]'
~~~

## stmt · Auto_Jobs_Applier_AIHawk/5

~~~text
'    def formatted_job_information(self):\n'
原来 11 个    '   ' ' def' ' formatted' '_' 'job' '_' 'information' '(' 'self' '):' '\n'
现在 8 个    '    def' ' formatted' '_' 'job' '_' 'information' '(self):' '\n'
~~~

## stmt_func · Auto_Jobs_Applier_AIHawk/4

~~~text
'        logger.debug("Processing form element")\n        if self._is_upload_field(element):\n            self._handle_upload_fields(element, job)\n        else:\n            self._fill_additional_questions()\n'
原来 51 个    '       ' ' logger' '.' 'debug' '("' 'Processing' ' form' ' element' '")' '\n' '       ' ' if' ' self' '._' 'is' '_' 'upload' '_' 'field' '(' 'element' '):' '\n' '           ' ' self' '._' 'handle' '_' 'upload' '_' 'fields' '(' 'element' ',' ' job' ')' '\n' '       ' ' else' ':' '\n' '           ' ' self' '._' 'fill' '_' 'additional' '_' 'questions' '()' '\n'
现在 44 个    '       ' ' logger' '.' 'debug' '("' 'Processing' ' form' ' element' '")' '\n' '        if' ' self._' 'is_' 'upload' '_' 'field' '(' 'element' '):' '\n' '           ' ' self._' 'handle' '_' 'upload' '_' 'fields' '(' 'element' ',' ' job' ')' '\n' '        else:' '\n' '           ' ' self._' 'fill' '_' 'additional' '_' 'questions' '()' '\n'
~~~

## stmt_suffix · Auto_Jobs_Applier_AIHawk/5

~~~text
'rmation(self):\n'
原来 6 个    'rm' 'ation' '(' 'self' '):' '\n'
现在 4 个    'rm' 'ation' '(self):' '\n'
~~~
