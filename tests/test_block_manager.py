import unittest

from miniinfer.runtime.block_manager import BlockManager


class TestBlockManager(unittest.TestCase):

    def test_allocate_by_tokens(self):

        manager = BlockManager(
            num_blocks=10,
            block_size=16,
        )

        table = manager.allocate("req1", 35)

        self.assertEqual(table, [0, 1, 2])
        self.assertEqual(manager.num_used_blocks, 3)
        self.assertEqual(manager.num_free_blocks, 7)

    def test_incremental_allocation(self):

        manager = BlockManager(10, 16)

        # 15 tokens: 1 block
        manager.allocate("req1", 15)

        self.assertEqual(
            manager.get_block_table("req1"),
            [0],
        )

        # 16 tokens: still 1 block
        manager.allocate("req1", 16)

        self.assertEqual(
            manager.get_block_table("req1"),
            [0],
        )

        # 17 tokens: needs 2 blocks
        manager.allocate("req1", 17)

        self.assertEqual(
            manager.get_block_table("req1"),
            [0, 1],
        )

    def test_logical_to_physical_mapping(self):

        manager = BlockManager(10, 16)

        # Request A gets physical block 0
        manager.allocate("A", 1)

        # Request B gets physical block 1
        manager.allocate("B", 1)

        # Request A expands and gets physical block 2
        manager.allocate("A", 17)

        table = manager.get_block_table("A")

        self.assertEqual(table, [0, 2])

        # Token 0 -> physical block 0, offset 0
        self.assertEqual(
            manager.get_physical_block("A", 0),
            (0, 0),
        )

        # Token 15 -> physical block 0, offset 15
        self.assertEqual(
            manager.get_physical_block("A", 15),
            (0, 15),
        )

        # Token 16 -> physical block 2, offset 0
        self.assertEqual(
            manager.get_physical_block("A", 16),
            (2, 0),
        )

    def test_free_request(self):

        manager = BlockManager(4, 16)

        manager.allocate("A", 17)
        manager.allocate("B", 16)

        self.assertEqual(manager.num_used_blocks, 3)

        manager.free_request("A")

        self.assertEqual(manager.num_used_blocks, 1)
        self.assertEqual(manager.num_free_blocks, 3)

        manager.free_request("B")

        self.assertEqual(manager.num_used_blocks, 0)
        self.assertEqual(manager.num_free_blocks, 4)

    def test_free_last_block(self):

        manager = BlockManager(4, 16)

        manager.allocate("A", 32)

        manager.free(1)

        self.assertEqual(
            manager.get_block_table("A"),
            [0],
        )

        manager.free(0)

        self.assertEqual(
            manager.get_block_table("A"),
            [],
        )

        self.assertEqual(manager.num_free_blocks, 4)

    def test_cannot_free_middle_block(self):

        manager = BlockManager(4, 16)

        manager.allocate("A", 32)

        with self.assertRaises(ValueError):
            manager.free(0)

        self.assertEqual(
            manager.get_block_table("A"),
            [0, 1],
        )

    def test_out_of_memory(self):

        manager = BlockManager(2, 16)

        manager.allocate("A", 32)

        with self.assertRaises(MemoryError):
            manager.allocate("B", 1)

        self.assertEqual(manager.num_used_blocks, 2)

        self.assertEqual(
            manager.get_block_table("B"),
            [],
        )

    def test_invalid_token_position(self):

        manager = BlockManager(4, 16)

        manager.allocate("A", 16)

        with self.assertRaises(IndexError):
            manager.get_physical_block("A", 16)

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):
            BlockManager(0, 16)

        with self.assertRaises(ValueError):
            BlockManager(10, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
