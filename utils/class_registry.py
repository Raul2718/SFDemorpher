import inspect
import typing
import omegaconf
import dataclasses


class ClassRegistry:
    def __init__(self):
        self.classes = dict()
        self.args = dict()
        self.arg_keys = None

    def __getitem__(self, item):
        return self.classes[item]

    def make_dataclass_from_init(self, func, name, arg_keys, stop_args):
        args = inspect.signature(func).parameters

        processed_args = []
        for k, v in args.items():
            if k in stop_args:
                continue

            # required arg => missing
            if v.default is inspect.Parameter.empty:
                processed_args.append((k, typing.Any, omegaconf.MISSING))

            # optional arg (default None)
            elif v.default is None:
                processed_args.append((k, typing.Optional[typing.Any], None))

            # has some other default
            else:
                default_val = v.default
                # handle mutable defaults
                if isinstance(default_val, (list, dict, set)):
                    processed_args.append(
                        (k, type(default_val), dataclasses.field(default_factory=lambda d=default_val: d.copy()))
                    )
                else:
                    processed_args.append((k, type(default_val), dataclasses.field(default=default_val)))

        if arg_keys:
            self.arg_keys = arg_keys
            arg_classes = dict()
            for key in arg_keys:
                arg_classes[key] = dataclasses.make_dataclass(key, processed_args)
            return dataclasses.make_dataclass(
                name,
                [(k, v, dataclasses.field(default_factory=v)) for k, v in arg_classes.items()],
            )
        return dataclasses.make_dataclass(name, processed_args)

    def make_dataclass_from_classes(self, name):
        return dataclasses.make_dataclass(
            name,
            [(k, v, dataclasses.field(default_factory=v)) for k, v in self.classes.items()],
        )

    def make_dataclass_from_args(self, name):
        return dataclasses.make_dataclass(
            name,
            [(k, v, dataclasses.field(default_factory=v)) for k, v in self.args.items()],
        )

    def add_to_registry(self, name, arg_keys=None, stop_args=("self", "args", "kwargs")):
        def add_class_by_name(cls):
            self.classes[name] = cls
            self.args[name] = self.make_dataclass_from_init(cls.__init__, name, arg_keys, stop_args)
            return cls

        return add_class_by_name
