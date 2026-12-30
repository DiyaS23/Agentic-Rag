package com.example.orders.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.when;

import com.example.orders.model.Customer;
import com.example.orders.model.Order;
import com.example.orders.model.OrderStatus;
import com.example.orders.repository.CustomerRepository;
import com.example.orders.repository.OrderRepository;
import java.math.BigDecimal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

@ExtendWith(MockitoExtension.class)
class OrderServiceTest {

    @Mock
    private OrderRepository orderRepository;

    @Mock
    private CustomerRepository customerRepository;

    @InjectMocks
    private OrderService orderService;

    @Test
    void createOrder_ShouldReturnOrder() {
        Customer customer = new Customer(1L, "Alice Example", "alice@example.com");
        when(customerRepository.findById(1L)).thenReturn(customer);
        when(orderRepository.save(any(Order.class))).thenAnswer(inv -> inv.getArgument(0));

        Order order = orderService.createOrder(1L, new BigDecimal("25.00"));

        assertEquals("Alice Example", order.getCustomerName());
        assertEquals(OrderStatus.NEW, order.getStatus());
    }

    @Test
    void createOrder_UnknownCustomer_ShouldThrow() {
        when(customerRepository.findById(99L)).thenReturn(null);

        assertThrows(IllegalArgumentException.class,
                () -> orderService.createOrder(99L, BigDecimal.TEN));
    }

    @Test
    void cancelOrder_ShouldSetCancelledStatus() {
        Order existing = new Order(1L, "Alice Example", BigDecimal.TEN);
        when(orderRepository.findById(5L)).thenReturn(existing);
        when(orderRepository.save(existing)).thenReturn(existing);

        Order result = orderService.cancelOrder(5L);

        assertEquals(OrderStatus.CANCELLED, result.getStatus());
    }
}
