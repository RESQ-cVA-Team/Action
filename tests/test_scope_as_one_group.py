import unittest

from src.domain.graphql.request import DataOrigin, GraphQLQueryGenerator


def _origin_arg(**ids: list[int]) -> str:
    return GraphQLQueryGenerator._generate_data_origin_arg(DataOrigin(**ids))


class ScopeAsOneGroupTests(unittest.TestCase):
    def test_one_provider_or_group_is_sent_as_it_is(self) -> None:
        self.assertEqual(_origin_arg(providerId=[279]), "dataOrigin: {providerId: [279]}")
        self.assertEqual(_origin_arg(providerGroupId=[42]), "dataOrigin: {providerGroupId: [42]}")

    def test_several_are_one_custom_group(self) -> None:
        self.assertEqual(_origin_arg(providerId=[279, 280]), 'dataOrigin: {customGroup: [{name: "scope", providerIds: [279, 280]}]}')
        self.assertEqual(
            _origin_arg(providerId=[279], providerGroupId=[42]),
            'dataOrigin: {customGroup: [{name: "scope", providerIds: [279], providerGroupId: [42]}]}',
        )


if __name__ == "__main__":
    unittest.main()
